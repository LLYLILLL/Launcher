// xy는 이전 프레임으로의 픽셀 오프셋, z는 깊이 이력 허용, w는 물체 범주.
Texture2D<float> depth9:register(t0,space2);
Texture2D<float4> flow9:register(t1,space2);
Texture2D<float> last9:register(t2,space2);
cbuffer Reproject9:register(b0,space3){float4x4 reproj9;float4 frame9;};
float4 finish9_fs(float4 p:SV_Position):SV_Target0 {
    int3 at=int3(p.xy,0);
    float z=depth9.Load(at);
    if(z>=1.0)return float4(0,0,0,-2);
    float4 geom=flow9.Load(at);
    if(frame9.z<0.5 || geom.a<0)return float4(0,0,0,-1);
    float2 sz=frame9.xy;
    float2 shift=geom.xy;
    float expect=geom.z;
    if(geom.w<0.5){
        shift=0;expect=z;
        if(frame9.w>0.5){
            float2 uv=p.xy/sz;
            float4 q=mul(reproj9,float4(uv*float2(2,-2)+float2(-1,1),z,1));
            if(q.w<=0.00001)return float4(0,0,0,-1);
            shift=(q.xy/q.w*float2(.5,-.5)+.5)*sz-p.xy;
            expect=q.z/q.w;
        }
    }
    float2 old=p.xy+shift;
    if(any(old<0)||any(old>=sz)||expect<0||expect>=1)return float4(0,0,0,-1);
    float ref=last9.Load(int3(old,0));
    float allowed=ref<1 && abs(ref-expect)<=max(2.e-6,0.002*(1-expect)) ? 1 : 0;
    return float4(shift,allowed,geom.w);
}
