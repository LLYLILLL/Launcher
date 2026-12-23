"""고정한 소스의 복사본 두 곳만 교체한다. 원본 셰이더는 같은 실행 파일에 남긴다."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import re
import json

ROOT = Path(__file__).resolve().parents[1]
GPU = ROOT/'.local/upstream/src/render3d'
DEST = ROOT/'.local/work/renderer'
GLSL = ROOT/'.local/tooling/glslang-16.6.0/bin/glslang.exe'
EXPECTED = {'terrain_v2.hpp':'767f2f2064f6312885f2f0bb09585e8b12f5c708e9f1ffe1ca0043e730c0a978',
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


def build(dxc):
    DEST.mkdir(exist_ok=True,parents=True)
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
    for label,shader in (('open',base),('fog',code)):
        path=write('terrain_interior_'+label+'.hlsl',interior(shader))
        spv,dxil=compile_shader(path,'terrain3_fs',dxc,'-inside-'+label)
        h+=array('koInside_'+label,spv)
    write('ko_shaders.inc',h)
    cpp=once(source('shader_blobs.cpp'),'#include <cstddef>','#include <cstddef>\n#include "ko_shaders.inc"')
    cpp=once(cpp,'    SDL_GPUShader* s = SDL_CreateGPUShader(dev, &ci);','''
    SDL_GPUShader* s = nullptr;
    if (inside) {
        if (format != SDL_GPU_SHADERFORMAT_SPIRV || id != ShaderId::Terrain3Fs) return nullptr;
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
    cpp=once(cpp,anchor,'''SDL_GPUShader* createOpenTerrain(SDL_GPUDevice* dev, int inside) {
    return create(dev, ShaderId::Terrain3Fs, 13, 3, 1, false, true, inside);
}

'''+anchor)
    write('ko_blobs.cpp',cpp)
    (DEST/'render3d').mkdir(exist_ok=True)
    head=once(source('terrain_v2.hpp'),'    SDL_GPUGraphicsPipeline* faithPipe_ = nullptr;',
              '    SDL_GPUGraphicsPipeline* insidePipe_[2]{};\n    SDL_GPUGraphicsPipeline* openPipe_ = nullptr;\n    SDL_GPUGraphicsPipeline* faithPipe_ = nullptr;')
    write('render3d/terrain_v2.hpp',head)
    terrain=once(source('terrain_v2.cpp'),'namespace d2k::render3d {',
                  'namespace d2k::render3d {\nSDL_GPUShader* createOpenTerrain(SDL_GPUDevice*, int);')
    terrain=once(terrain,'    if (faithPipe_) SDL_ReleaseGPUGraphicsPipeline(dev_, faithPipe_);',
                 '''    for (auto* pipe : insidePipe_) if (pipe) SDL_ReleaseGPUGraphicsPipeline(dev_, pipe);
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
            }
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
    write('ko_terrain.cpp',terrain)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dxc',required=True)
    build(a.parse_args().dxc)
