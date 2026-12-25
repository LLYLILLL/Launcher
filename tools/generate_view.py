"""추가 셰이더의 원본을 컴파일하고 코드 변경분을 별도 작업 폴더에 적용한다."""
import json,hashlib,subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'components'
GLSL=ROOT/'.local/tooling/glslang-16.6.0/bin/glslang.exe'
DEST=ROOT/'.local/work/renderer'
BASE=ROOT/'.local/upstream'
import struct
def fix_msaa(p):
    data=p.read_bytes()
    w=list(struct.unpack('<%dI'%(len(data)//4),data))
    assert w[0]==0x07230203
    pos=5;ops=[]
    while pos<len(w):
        size=w[pos]>>16
        assert size>0
        ops.append((w[pos]&65535,pos))
        pos+=size
    assert pos==len(w)
    ms,=[w[i+1] for op,i in ops if op==25 and w[i+6]==1]
    combined,=[w[i+1] for op,i in ops if op==27 and w[i+2]==ms]
    pointer,=[i for op,i in ops if op==32 and w[i+3]==combined]
    names={w[i+2] for op,i in ops if op==59 and w[i+1]==w[pointer+1]}
    bindings={w[i+3] for op,i in ops if op==71 and w[i+1] in names and w[i+2]==33}
    builtins=[w[i+3] for op,i in ops if op==71 and w[i+2]==11]
    print('MSAA 텍스처',bindings,'입력',builtins)
    assert bindings=={13,14,15} and builtins==[15]
    w[pointer+3]=ms
    reads=set()
    for op,i in ops:
        if op==61 and w[i+3] in names:
            assert w[i+1]==combined
            w[i+1]=ms;reads.add(w[i+2])
    converted=set()
    for op,i in ops:
        if op==100 and w[i+3] in reads:
            assert w[i+1]==ms and w[i]>>16==4
            w[i]=(4<<16)|83
            converted.add(w[i+3])
    assert converted==reads and len(reads)>=3
    p.write_bytes(struct.pack('<%dI'%len(w),*w))

def once(s,k,v):
    if s.count(k)!=1:raise ValueError(k)
    return s.replace(k,v)

# Only used for opaque PBR draws checked by the model uploader and draw queue.
def program(src):
    a=src.index('float4 model_pbr_fs(')
    i=src.index('\n}',a)
    s=src[a:i+2]
    s=s[:s.index('    if (i.params.w')]+s[s.index('    float4 c = i.color;'):]
    s=once(s,'if (t.a < 0.5) discard;','')
    s=s[:s.index('    if (mWalkMode.w')]+s[s.index('    if (i.pbr.z'):]
    s=s[:s.index('    if (mDust.z')]+s[s.index('    if (rockK > 0.0)'):]
    assert 'discard;' not in s
    return src[:a]+'[earlydepthstencil]\n'+s

def generate():
    manifest=json.loads((SRC/'shaders.json').read_bytes())
    DEST.mkdir(exist_ok=True,parents=True)
    for key,item in manifest.items():
        blob=DEST/(key+'.spv')
        entry=item['entry']
        stage='vert' if entry.endswith('_vs') else 'frag'
        src=SRC/'hlsl'/(key+'.hlsl')
        if key=='solidCode15':
            src=DEST/(key+'.hlsl')
            src.write_text(program((BASE/'src/render3d/shaders.hlsl').read_text('utf-8-sig')),'utf8',newline='\n')
        cmd=[GLSL,'-D','-V','--target-env',item['target'],'--auto-sampled-textures','-S',stage,
             '-e',entry,'--source-entrypoint',entry,'-o',blob,src]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        if key=='load8':fix_msaa(blob)
        value=blob.read_bytes()
        if hashlib.sha256(value).hexdigest()!=item['digest']:raise ValueError('컴파일 결과 불일치 '+key)
        lines=[','.join(str(b) for b in value[i:i+40])+',' for i in range(0,len(value),40)]
        if key=='solidCode15':
            lines=[''.join(f'0x{b:02x},' for b in value[i:i+40]) for i in range(0,len(value),40)]
        (DEST/(key+'.inc')).write_text('alignas(4) static constexpr unsigned char '+key+'[] = {\n'+'\n'.join(lines)+'\n};\n','ascii')
    print(len(manifest),'개 셰이더 일치')
    for patch in sorted((SRC/'changes').glob('*.patch')):
        path=(patch.read_text('utf8').splitlines()[0])[6:]
        original=(BASE/path).read_text('utf-8-sig')
        target=DEST/Path(path).name
        target.write_text(original,'utf8',newline='\n')
        subprocess.run(['git','apply','--no-index','--whitespace=nowarn','-p'+str(len(Path(path).parts)),str(patch)],cwd=DEST,check=True,
                       env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(DEST.parent.resolve())))
    models=DEST/'models.cpp'
    marker='#include "solidCode15.inc"'
    models.write_text(once(models.read_text('utf8'),marker,(DEST/'solidCode15.inc').read_text('ascii').rstrip()),'utf8',newline='\n')
    (DEST/'ko_blobs.cpp').write_text((SRC/'ko_blobs.cpp.in').read_text('utf8'),'utf8')
    (DEST/'campaign_import.hpp').write_text((SRC/'campaign_import.hpp').read_text('utf8'),'utf8')
if __name__=='__main__':generate()
