"""지도 안쪽의 월드 재질 계수를 만든다. 원래의 스파이스 격자와 표면 캐시는 유지한다."""
import re

# 지형의 위치만으로 정해지는 신호를 원래 순서대로 보간한다. 셀마다
# [왼쪽, 오른쪽-왼쪽]을 두 줄 저장한다. 보간 후의 색이나 법선을 저장하지 않는다.
GRID = """
cbuffer WorldLayout : register(b0, space3) { float4 worldLayout; };
float4 ko_grid_fs(float4 pos : SV_Position) : SV_Target0 {
    if (pos.y >= worldLayout.x) {
        const float2 cell = floor(pos.xy - float2(64.0, worldLayout.x + 64.0));
        const float2 left = float2(hash12(cell), hash12(cell + float2(0, 1)));
        const float2 right = float2(hash12(cell + float2(1, 0)), hash12(cell + float2(1, 1)));
        const float2 delta = right - left;
        return float4(left.x, delta.x, left.y, delta.y);
    }
    const float2 i = floor(pos.xy - 64.0);
    return float4(hash12(i), hash12(i + float2(1, 0)), hash12(i + float2(0, 1)), hash12(i + float2(1, 1)));
}
"""
LOOKUP = """
float worldMaterial(float2 p) {
    const float2 i = floor(p), f = frac(p);
    const float2 u = f * f * (3.0 - 2.0 * f);
    uint width, height;
    T3Far.GetDimensions(width, height);
    const int2 origin = int2(64, 64 + int(height / 2u));
    const float4 v = T3Far.Load(int3(int2(i) + origin, 0));
    const float2 rows = v.xz + u.x * v.yw;
    return lerp(rows.x, rows.y, u.y);
}
"""
def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError('지형 셰이더 변경 감지 · '+old[:60])
    return s.replace(old,new)

def table(base):
    a=base.index('float hash12(float2 p) {')
    b=base.index('\n}',a)+2
    return base[a:b]+'\n'+GRID

def material(s):
    # 스파이스가 없거나 표면이 바위로 덮인 곳에서는 입자 혼합이 0이다.
    a=s.index('float4 terrain3_fs(')
    header,frag=s[:a],s[a:]
    header=once(header,'    const float clump = vnoise(p / 21.0',
        '    [branch] if (presence <= 0.0) return float2(0.0, 0.0);\n    const float clump = vnoise(p / 21.0')
    frag=once(frag,'if (near.b > 0.5 && spiceOut > 0.0) {',
        '[branch] if (near.b > 0.5 && spiceOut > 0.0 && rockW < 1.0) {')
    i=frag.index('        const float amount = (sf.x + sf.y)')
    j=frag.index('\n    }',i)
    frag=frag[:i]+'        [branch] if (sf.x > 0.0) {\n'+'\n'.join('    '+x for x in frag[i:j].splitlines())+'\n        }'+frag[j:]
    frag=once(frag,'if (g.r > 0.02 || g.g > 0.004) {',
        '[branch] if (rockW > 0.0 && (g.r > 0.02 || g.g > 0.004)) {')
    frag=once(frag,'if (halo > 0.0) spice =','[branch] if (halo > 0.0) spice =')
    s=header+frag
    # 표본 5의 가중치는 항상 0이다. 나머지 레이어는 원래 순서로 합성한다.
    a=s.index('        for (int li = 0; li < 7; ++li) {',s.index('void reimagine('))
    b=s.index('\n        }',a)
    body=s[s.index('\n',a)+1:b]
    if 'wl[5] = 0.0;' not in s or body.count('photoAdd(')!=2:
        raise ValueError('지형 레이어 순서 확인 필요')
    s=s[:a]+'\n'.join('        {\n            const int li = '+str(i)+';\n'+body+'\n        }' for i in (0,1,2,3,4,6))+s[b+10:]
    # 월드 XZ에 대한 상수 비율과 이동만 허용한다. 기울기, 바람, 움직이는 효과,
    # 조명과 시점, 낮은 간격의 고주파수는 현재 프레임의 좌표를 사용한다.
    pattern=re.compile(r'vnoise\(p / ([0-9]+\.[0-9]+)(?: \+ ([0-9]+\.[0-9]+))?\)')
    calls=[]
    def replace(match):
        step=float(match[1])
        offset=float(match[2] or 0)
        if step<4.0 or offset>41.0:
            return match[0]
        calls.append((step,offset))
        return 'worldMaterial'+match[0][len('vnoise'):]
    for start,end in [('float2 spiceField(', 'float spots('),('void reimagine(', 'float groundValue('),
                      ('float4 terrain3_fs(', '    float3 sp = i.wpos;')]:
        i=s.index(start)
        j=s.index(end,i)
        s=s[:i]+pattern.sub(replace,s[i:j])+s[j:]
    if len(calls)!=41:
        raise ValueError('월드 표본 좌표 확인 필요')
    s=once(s,'float2 spiceField(', 'float worldMaterial(float2 p);\nfloat2 spiceField(')
    return once(s,'float groundValue(float2 p) {',LOOKUP+'\nfloat groundValue(float2 p) {')
