"""고정한 소스의 렌더링 관련 복사본만 교체한다. 원본 셰이더는 같은 실행 파일에 남긴다."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import re
import json
import importlib.util

_spec = importlib.util.spec_from_file_location('world_material', Path(__file__).with_name('world_material.py'))
world_material = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(world_material)

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT/'.local/upstream/src/render3d'
DEST = ROOT/'.local/work/renderer'
GLSL = ROOT/'.local/tooling/glslang-16.6.0/bin/glslang.exe'
EXPECTED = {'../render/art_pack.cpp':'2f27da6db012ac244a90179a7c2ce98710f4f04140f65d194e225b38c7ab99eb',
            'terrain_v2.hpp':'767f2f2064f6312885f2f0bb09585e8b12f5c708e9f1ffe1ca0043e730c0a978',
            'terrain_v2.cpp':'0f9150c15bb8e4316754b41ab44923c0d716b1546366dbadb1a03520243103fd',
            'shaders.hlsl':'c2bd89e926cf05aa784ff75e5079acd5d889ed17b8743b5939a592f8eb7eb803',
            'shader_blobs.cpp':'9cbc830bac7528711380823d082748a2210ca12009ce581683df26655225bd33'}


def source(filename):
    raw = (GPU/filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED[filename]:
        raise SystemExit('기준 소스 변경 감지 · 새 버전의 렌더링 코드 검토 필요')
    return raw.decode('utf8').replace('\r\n','\n')


def once(text,before,after):
    if text.count(before)!=1:
        raise ValueError(before)
    return text.replace(before,after)


def write(name, text):
    path=DEST/name
    if not path.exists() or path.read_text('utf8')!=text:
        path.write_text(text,encoding='utf8',newline='\n')
    return path


def compile_shader(src,entry,dxc,suffix=''):
    name=entry+suffix
    spv=DEST/(name+'.spv')
    dx=DEST/(name+'.dxil')
    subprocess.run([GLSL,'-D','-V','--target-env','vulkan1.0','--auto-sampled-textures','-S','frag',
                    '-e',entry,'--source-entrypoint',entry,'-o',spv,src],check=True)
    subprocess.run([dxc,'-nologo','-T','ps_6_0','-E',entry,'-O3','-Qstrip_debug','-Qstrip_reflect',
                    '-Fo',dx,src],check=True)
    return spv.read_bytes(),dx.read_bytes()


def array(name,blob):
    rows=[''.join(f'0x{b:02x},' for b in blob[i:i+40]) for i in range(0,len(blob),40)]
    return 'alignas(4) static constexpr unsigned char '+name+'[] = {\n'+'\n'.join(rows)+'\n};\n'


def interior(hlsl):
    """Reimagined의 자연색·사진 지형이 켜진 지도 내부 전용. 외곽과 탑다운은 기본 경로를 사용한다."""
    start=hlsl.index('void reimCliff(')
    a,b=hlsl[:start],hlsl[start:]
    for key,val in [('t3Reim[0].x','1.0'), ('t3Photo[0].x','1.0'), ('t3Reim[3].w','1.0'),
                    ('t3Reim[3].z','1.0'), ('sk.y > 1.5','false'), ('t3Guide.z > 0.5','false')]:
        if key not in b:raise ValueError('지형 조건 변경 감지 '+key)
        b=b.replace(key,val)
    return a+b


def filter_terrain_guide(s):
    a=s.index('float4 guideX(')
    x=s.index('{',a)
    y=s.index('\n}',x)
    assert 'if (sk.y < 1.5) return guideAt(p, mapSize, texPerPx, lod);' in s[x:y]
    s=s[:x+1]+'''
    // 지도 안쪽에서는 바깥 지형의 혼합 계수가 항상 0이다.
    return guideAt(p, mapSize, texPerPx, lod);'''+s[y:]
    # 원래 선형 표본은 0.5 레벨을 넘을 때만 사용한다. 나머지 5표본 필터는 그대로 둔다.
    a=s.index('float4 guideAt(')
    x=s.index('    const float4 lin =',a)
    y=s.index('    const float2 size =',x)
    assert 'if (lod >= 1.0) return lin;' in s[x:y]
    s=s[:x]+'''    if (lod >= 1.0) return T3Guide.SampleLevel(T3GuideSamp, p / mapSize, lod);
'''+s[y:]
    old='    return lerp(r, lin, smoothstep(0.5, 1.0, lod));'
    assert s.count(old)==1
    s=s.replace(old,'''    [branch] if (lod <= 0.5) return r;
    const float4 lin = T3Guide.SampleLevel(T3GuideSamp, p / mapSize, lod);
'''+old)
    return s


def interior_samples(s):
    s=filter_terrain_guide(s)
    a='const bool relief = near.a > 0.0 || lod >= 2.0;'
    b='if (near.b > 0.0 && spiceOut > 0.0)'
    assert s.count(a)==s.count(b)==1
    # 원본 높이 지도는 한 칸 32텍셀, 범위 여유 두 칸. 낮은 해상도 자료의 기존 판정을 보존한다.
    s=s.replace(a,'''const bool relief = lod >= 2.0 || near.a > (tpp >= 1.0 ? 0.5 : 0.0);''')
    # 향신료 분포를 읽는 최대 거리 22.5 + 18 + 32는 세 칸의 96px 이내다.
    # 닿을 수 있는 지점은 원래 세 칸 마스크의 네 모서리가 모두 1이다.
    s=s.replace(b,'if (near.b > 0.5 && spiceOut > 0.0)')
    return s


def lattice_source(hlsl):
    """셀 위치에만 의존하는 무늬의 네 꼭짓점을 GPU에서 미리 계산한다."""
    if 'Texture2D<float4> T3Far : register(t8, space2);' not in hlsl:
        raise ValueError('지형 텍스처 슬롯 확인 필요')
    # 지도 안쪽에서만 비어 있는 외곽 지형의 8번 슬롯을 쓴다.
    start=hlsl.index('float spiceRelH(')
    end=hlsl.index('\n}',start)
    body=hlsl[start:end]
    if body.count('vnoise(')!=4 or 'p / 3.6 + 13.0' not in body:
        raise ValueError('향신료 높이 표본 위치 검토 필요')
    lookup="""
float groundValue(float2 p) {
    const float2 i = floor(p), f = frac(p);
    const float2 u = f * f * (3.0 - 2.0 * f);
    const float4 v = T3Far.Load(int3(int2(i) + 64, 0));
    return lerp(lerp(v.x, v.y, u.x), lerp(v.z, v.w, u.x), u.y);
}

"""
    return hlsl[:start]+lookup+body.replace('vnoise(', 'groundValue(')+hlsl[end:]


def build_table(base,dxc):
    start=base.index('float hash12(float2 p) {')
    end=base.index('\n}',start)+2
    shader=base[start:end]+"""
float4 ko_grid_fs(float4 pos : SV_Position) : SV_Target0 {
    const float2 i = floor(pos.xy - 64.0);
    return float4(hash12(i), hash12(i + float2(1, 0)), hash12(i + float2(0, 1)), hash12(i + float2(1, 1)));
}
"""
    spv,_=compile_shader(write('ko_grid.hlsl',shader),'ko_grid_fs',dxc)
    return array('koTable',spv)


TABLE_CPP="""
SDL_GPUTexture* createGroundTable(SDL_GPUDevice* dev, int width, int height) {
    constexpr auto fmt = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT;
    constexpr auto usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    if (!SDL_GPUTextureSupportsFormat(dev, fmt, SDL_GPU_TEXTURETYPE_2D, usage)) return nullptr;
    SDL_GPUShaderCreateInfo ci{};
    ci.code = koTable;
    ci.code_size = sizeof(koTable);
    ci.format = SDL_GPU_SHADERFORMAT_SPIRV;
    ci.stage = SDL_GPU_SHADERSTAGE_FRAGMENT;
    ci.entrypoint = "ko_grid_fs";
    auto* vs = createShader(dev, ShaderId::FxcVs, 0, 0);
    auto* fs = SDL_CreateGPUShader(dev, &ci);
    SDL_GPUColorTargetDescription ct{};
    ct.format = fmt;
    SDL_GPUGraphicsPipelineCreateInfo pi{};
    pi.vertex_shader = vs;
    pi.fragment_shader = fs;
    pi.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    pi.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    pi.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    pi.rasterizer_state.enable_depth_clip = true;
    pi.target_info.color_target_descriptions = &ct;
    pi.target_info.num_color_targets = 1;
    auto* pipe = vs && fs ? SDL_CreateGPUGraphicsPipeline(dev, &pi) : nullptr;
    if (vs) SDL_ReleaseGPUShader(dev, vs);
    if (fs) SDL_ReleaseGPUShader(dev, fs);
    if (!pipe) return nullptr;
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.format = fmt;
    ti.usage = usage;
    ti.width = Uint32(width);
    ti.height = Uint32(height);
    ti.layer_count_or_depth = ti.num_levels = 1;
    auto* tex = SDL_CreateGPUTexture(dev, &ti);
    auto* cmd = tex ? SDL_AcquireGPUCommandBuffer(dev) : nullptr;
    SDL_GPUColorTargetInfo target{};
    target.texture = tex;
    target.load_op = SDL_GPU_LOADOP_DONT_CARE;
    target.store_op = SDL_GPU_STOREOP_STORE;
    auto* pass = cmd ? SDL_BeginGPURenderPass(cmd, &target, 1, nullptr) : nullptr;
    bool ready = false;
    if (pass) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
        SDL_EndGPURenderPass(pass);
        ready = SDL_SubmitGPUCommandBuffer(cmd);
    } else if (cmd) {
        SDL_CancelGPUCommandBuffer(cmd);
    }
    SDL_ReleaseGPUGraphicsPipeline(dev, pipe);
    if (!ready && tex) SDL_ReleaseGPUTexture(dev, tex);
    return ready ? tex : nullptr;
}
"""

def pack_search():
    """첫 실행의 프리셋이 경로 지정 전에 저장한 빈 검색 결과를 재사용하지 않는다."""
    cpp=source('../render/art_pack.cpp')
    cpp=once(cpp,'void ArtPack::setUserDirOverride(const std::string& dir) { userDirOverride() = dir; }',
             '''void ArtPack::setUserDirOverride(const std::string& dir) {
    if (userDirOverride() == dir) return;
    userDirOverride() = dir;
    invalidate();
}''')
    cpp=once(cpp,'''    if (scanned == 0 || now - scanned > 2000) {
        scanned = now + 1;''',
             '''    static int lastGeneration = -1;
    const int currentGeneration = generation();
    if (scanned == 0 || lastGeneration != currentGeneration || now + 1 - scanned > 2000) {
        scanned = now + 1;
        lastGeneration = currentGeneration;''')
    write('ko_art_pack.cpp',cpp)


def build(dxc):
    DEST.mkdir(exist_ok=True,parents=True)
    pack_search()
    # 마지막 fwidth 이후에만 분기한다. 단일 밉맵 자원인 향신료는 레벨 0을 명시한다.
    # 완전히 가려진 픽셀도 원본처럼 불투명한 검은색과 같은 깊이를 기록한다.
    base=source('shaders.hlsl')
    before,body=base.split('float4 terrain3_fs(TVOut i) : SV_Target0 {')
    assert 'rgb = lerp(rgb, t2FogColor.rgb, f) * (1.0 - s2);' in body
    marker='    const float aaC = max(fwidth(toneC) * 0.7, 0.012);'
    body=once(body,marker,marker+"""
    [branch] if (s2 == 1.0) return float4(0.0, 0.0, 0.0, 1.0);""")
    start=before.index('float2 spiceField(')
    end=before.index('\n}',start)
    field=before[start:end].replace('T2Spice.Sample(', 'T2Spice.SampleLevel(').replace('/ mapSize).r','/ mapSize, 0.0).r')
    if field.count('/ mapSize, 0.0)')!=9:raise ValueError('향신료 텍스처 경로 변경')
    before=before[:start]+field+before[end:]
    body=once(body,'        if (w[m] >= 0.004) {','        [branch] if (w[m] >= 0.004) {')
    body=once(body,'            if (steepGeo &&','            [branch] if (steepGeo &&')
    code=before+'float4 terrain3_fs(TVOut i) : SV_Target0 {'+body
    # 입체 장면의 자연색 보정 경로에서만 명도 대비를 제한적으로 높인다.
    # 원래 색상 비율을 유지하고 주변 최솟값·최댓값을 벗어나는 테두리를 방지한다.
    code=once(code,'    const float3 s = tmScene.Sample(tmSceneSamp, i.uv).rgb * i.color.rgb;', '''
    float3 s = tmScene.Sample(tmSceneSamp, i.uv).rgb * i.color.rgb;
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
    }''')
    path=write('terrain_ko.hlsl',code)
    h=''
    original=(GPU/'shaders_spirv.inc').read_text('utf8')
    for entry in ('terrain3_fs','tonemap_fs'):
        ref,_=compile_shader(GPU/'shaders.hlsl',entry,dxc,'-ref')
        text=original.split('kSpirv_'+entry+'[]',1)[1].split('};',1)[0]
        shipped=bytes.fromhex(''.join(re.findall(r'0x([a-fA-F0-9]{2})',text)))
        print(entry,'기준 바이트 일치',shipped==ref,len(shipped),len(ref),flush=True)
        if not shipped or ref!=shipped:
            raise ValueError('기준 셰이더 오류')
        spv,dxil=compile_shader(path,entry,dxc)
        h+=array('koSpv_'+entry,spv)+array('koDxil_'+entry,dxil)
    world=''
    for label,shader in (('open',base),('fog',code)):
        path=write('terrain_interior_'+label+'.hlsl',interior(shader))
        spv,dxil=compile_shader(path,'terrain3_fs',dxc,'-inside-'+label)
        h+=array('koInside_'+label,spv)
        path=write('terrain_lattice_'+label+'.hlsl',interior_samples(lattice_source(interior(shader))))
        spv,_=compile_shader(path,'terrain3_fs',dxc,'-grid-'+label)
        h+=array('koGrid_'+label,spv)
        terrain=world_material.material(path.read_text('utf8'))
        path=write('world_'+label+'.hlsl',terrain)
        spv,_=compile_shader(path,'terrain3_fs',dxc,'-world-'+label)
        world+=array('koWorld_'+label,spv)
    table=world_material.table(base)
    spv,_=compile_shader(write('world_grid.hlsl',table),'ko_grid_fs',dxc,'-world')
    world+=array('koWorldTable',spv)
    write('ko_shaders.inc',h+build_table(base,dxc)+world)
    cpp=once(source('shader_blobs.cpp'),'#include <cstddef>','#include <cstddef>\n#include "ko_shaders.inc"')
    cpp=once(cpp,'    SDL_GPUShader* s = SDL_CreateGPUShader(dev, &ci);','''
    SDL_GPUShader* s = nullptr;
    if (inside) {
        if (format != SDL_GPU_SHADERFORMAT_SPIRV || id != ShaderId::Terrain3Fs) return nullptr;
        if (inside >= 3) {
            ci.code = inside == 3 ? koGrid_open : koGrid_fog;
            ci.code_size = inside == 3 ? sizeof(koGrid_open) : sizeof(koGrid_fog);
            return SDL_CreateGPUShader(dev, &ci);
        }
        ci.code = inside == 1 ? koInside_open : koInside_fog;
        ci.code_size = inside == 1 ? sizeof(koInside_open) : sizeof(koInside_fog);
        return SDL_CreateGPUShader(dev, &ci);
    }
    const bool terrain = id == ShaderId::Terrain3Fs;
    const bool clarity = id == ShaderId::TonemapFs && !SDL_getenv("D2K_KO_NO_CLARITY");
    if ((terrain || clarity) && !SDL_getenv("D2K_KO_STOCK") &&
        (format == SDL_GPU_SHADERFORMAT_SPIRV || format == SDL_GPU_SHADERFORMAT_DXIL)) {
        SDL_GPUShaderCreateInfo fast = ci;
        const bool vk = format == SDL_GPU_SHADERFORMAT_SPIRV;
        if (terrain) {
            fast.code = vk ? koSpv_terrain3_fs : koDxil_terrain3_fs;
            fast.code_size = vk ? sizeof(koSpv_terrain3_fs) : sizeof(koDxil_terrain3_fs);
        } else {
            fast.code = vk ? koSpv_tonemap_fs : koDxil_tonemap_fs;
            fast.code_size = vk ? sizeof(koSpv_tonemap_fs) : sizeof(koDxil_tonemap_fs);
        }
        s = SDL_CreateGPUShader(dev, &fast);
        if (s) SDL_Log("KO renderer: verified %s", e.name);
        else SDL_Log("KO renderer: fallback %s %s", e.name, SDL_GetError());
    }
    if (!s) s = SDL_CreateGPUShader(dev, &ci);''')
    # 안개가 없을 때는 가림 검사 때문에 느려지지 않도록 기본 파이프라인으로 그린다.
    cpp=once(cpp,'Uint32 storageBuffers, bool lite) {','Uint32 storageBuffers, bool lite, bool stock=false, int inside=0) {')
    cpp=once(cpp,'if ((terrain || clarity) &&','if (!stock && (terrain || clarity) &&')
    anchor='SDL_GPUShader* createShader(SDL_GPUDevice* dev, ShaderId id, Uint32 samplers, Uint32 uniforms, Uint32 storageBuffers) {'
    cpp=once(cpp,anchor,TABLE_CPP+'''SDL_GPUShader* createOpenTerrain(SDL_GPUDevice* dev, int inside) {
    return create(dev, ShaderId::Terrain3Fs, 13, 3, 1, false, true, inside);
}

'''+anchor)
    write('ko_blobs.cpp',cpp)
    (DEST/'render3d').mkdir(exist_ok=True)
    head=once(source('terrain_v2.hpp'),'    SDL_GPUGraphicsPipeline* faithPipe_ = nullptr;',
              '    SDL_GPUTexture* groundTable_ = nullptr;\n    int gridMapW_ = 0, gridMapH_ = 0;\n    SDL_GPUGraphicsPipeline* gridPipe_[2]{};\n    SDL_GPUGraphicsPipeline* insidePipe_[2]{};\n    SDL_GPUGraphicsPipeline* openPipe_ = nullptr;\n    SDL_GPUGraphicsPipeline* faithPipe_ = nullptr;')
    write('render3d/terrain_v2.hpp',head)
    terrain=once(source('terrain_v2.cpp'),'namespace d2k::render3d {',
                  'namespace d2k::render3d {\nSDL_GPUShader* createOpenTerrain(SDL_GPUDevice*, int);\nSDL_GPUTexture* createGroundTable(SDL_GPUDevice*, int, int);')
    terrain=once(terrain,'    if (faithPipe_) SDL_ReleaseGPUGraphicsPipeline(dev_, faithPipe_);',
                 '''    if (groundTable_) SDL_ReleaseGPUTexture(dev_, groundTable_);
    for (auto* pipe : gridPipe_) if (pipe) SDL_ReleaseGPUGraphicsPipeline(dev_, pipe);
    for (auto* pipe : insidePipe_) if (pipe) SDL_ReleaseGPUGraphicsPipeline(dev_, pipe);
    if (openPipe_) SDL_ReleaseGPUGraphicsPipeline(dev_, openPipe_);
    if (faithPipe_) SDL_ReleaseGPUGraphicsPipeline(dev_, faithPipe_);''')
    anchor='        faithPipe_ = createPipeline(dev_, pi, "terrain_v2 faithPipe");'
    terrain=once(terrain,anchor,anchor+'''
        if (faithPipe_ && !SDL_getenv("D2K_KO_STOCK")) {
            if (auto* open = createOpenTerrain(dev_, 0)) {
                pi.fragment_shader = open;
                openPipe_ = createPipeline(dev_, pi, "terrain_v2 open");
                SDL_ReleaseGPUShader(dev_, open);
            }
            if (!topDown_ && !SDL_getenv("D2K_KO_GENERIC")) {
                for (int i=0; i<2; ++i) {
                    if (auto* fs3 = createOpenTerrain(dev_, i+1)) {
                        pi.fragment_shader = fs3;
                        insidePipe_[i] = createPipeline(dev_, pi, "terrain_v2 inside");
                        SDL_ReleaseGPUShader(dev_, fs3);
                    }
                }
                if (insidePipe_[0] && !SDL_getenv("D2K_KO_NO_GRID")) {
                    for (int i=0; i<2; ++i) {
                        if (auto* gridFs = createOpenTerrain(dev_, i+3)) {
                            pi.fragment_shader = gridFs;
                            gridPipe_[i] = createPipeline(dev_, pi, "terrain_v2 grid");
                            SDL_ReleaseGPUShader(dev_, gridFs);
                        }
                    }
                }
            }
        }''')
    # 첫 사진 지형 사용 시에만 생성한다. 지도 경계를 넉넉히 포함하고 64 MiB에서 제한한다.
    anchor='        photo_ = PhotoTerrain::create(dev_, aniso_);'
    terrain=once(terrain,anchor,anchor+'''
        if (photo_ && gridPipe_[0] && gridPipe_[1] && guide_.res() > 0) {
            gridMapW_ = guide_.width() / guide_.res() * TerrainGuide::kPx;
            gridMapH_ = guide_.height() / guide_.res() * TerrainGuide::kPx;
            // spiceRelH samples p +/- 3.6 at most. The largest input is p/3.6 + 13.
            // Reserve 64 lattice cells on each side for neighbouring samples and edge extrapolation.
            const auto span = [](int n) { return int(std::ceil(double(n) / 3.6)) + 128; };
            const int w = span(gridMapW_), h = span(gridMapH_);
            if (w <= 2048 && h <= 2048) groundTable_ = createGroundTable(dev_, w, h);
            if (groundTable_) SDL_Log("KO lattice: %dx%d RGBA32F", w, h);
        }''')
    anchor='        SDL_BindGPUGraphicsPipeline(pass, faith ? faithPipe_ : terrainPipe_);'
    terrain=once(terrain,anchor,'''        const bool openView = faith && openPipe_ && !f.shroudOn;
        if (openView && !f.bake) {
            static const bool logged = [](){ SDL_Log("KO terrain: open"); return true; }();
            (void)logged;
        }
        // f.surround == 2 draws the outer ring, which uses its own mask and samples.
        const bool inside = faith && !topDown_ && !f.bake && f.surround != 2 &&
                            f.reimagined && f.naturalGrade && f.photo && photo_;
        auto* selected = inside ? insidePipe_[f.shroudOn ? 1 : 0] : nullptr;
        const bool grid = inside && groundTable_ && f.mapW <= float(gridMapW_) && f.mapH <= float(gridMapH_) && gridPipe_[f.shroudOn ? 1 : 0];
        if (grid) {
            selected = gridPipe_[f.shroudOn ? 1 : 0];
            static const bool gridLog = [](){ SDL_Log("KO ground: cached lattice"); return true; }();
            (void)gridLog;
        }
        if (selected) {
            if (f.shroudOn) {
                static const bool fogLog = [](){ SDL_Log("KO interior: fog"); return true; }();
                (void)fogLog;
            } else {
                static const bool openLog = [](){ SDL_Log("KO interior: open"); return true; }();
                (void)openLog;
            }
        }
        SDL_BindGPUGraphicsPipeline(pass, selected ? selected : (openView ? openPipe_ : (faith ? faithPipe_ : terrainPipe_)));''')
    bind='        SDL_BindGPUFragmentSamplers(pass, 0, sb, faith ? 13 : 7);'
    terrain=once(terrain,bind,'        if (grid) sb[8].texture = groundTable_;\n'+bind)
    write('ko_terrain.cpp',terrain)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dxc',required=True)
    build(a.parse_args().dxc)
