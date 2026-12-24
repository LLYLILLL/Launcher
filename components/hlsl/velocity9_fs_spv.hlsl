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
