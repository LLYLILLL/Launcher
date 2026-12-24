// 색을 섞지 않고 이전 HDR 화면을 현재 좌표로 옮긴다.
// 출력의 알파는 다음 시간축 필터가 과거 색을 버려야 할 정도다.
Texture2D<float4> before9:register(t0,space2);
SamplerState interp9:register(s0,space2);
Texture2D<float4> current9:register(t1,space2);
Texture2D<float4> velocity9:register(t2,space2);
cbuffer View9:register(b0,space3){float4 inverse9;};
float4 align9_fs(float4 p:SV_Position):SV_Target0{
    int3 at=int3(p.xy,0);
    float3 now=current9.Load(at).rgb;
    float4 v=velocity9.Load(at);
    if(v.z<0.5 || inverse9.z<0.5)return float4(now,1);
    float3 prev=before9.SampleLevel(interp9,(p.xy+v.xy)*inverse9.xy,0).rgb;
    float3 d=abs(now-prev)/(0.04+max(abs(now),abs(prev)));
    float reject=smoothstep(0.08,0.40,max(d.r,max(d.g,d.b)));
    return float4(prev,reject);
}
