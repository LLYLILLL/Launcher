# 대규모 3D 전투의 GPU 병목 조사

## 확인할 성능과 화질

OpenD2K 0.0.7의 3D Reimagined에서 렌더링 배율 100%, 3840×2160, 4배 MSAA, 16배 이방성 필터링, HDR 장면, 사진 지형, 자연색, 영화 수준 효과를 사용한다. 시간대는 해 질 무렵으로 고정하고 동일한 카메라와 시드 104를 사용한다. 내부 해상도를 낮추거나 효과의 재생 간격을 바꾸지 않는다.

## 실제 구현을 확인한 사례

| 프로젝트 | 확인한 구현 | 이번 지형 문제에 적용할 때의 판단 |
| --- | --- | --- |
| Warzone 2100 | 지도 격자에서 높이와 표면 방향을 미리 만들고, 가까운 구역 가운데 바뀐 부분을 갱신한다. [지형 계산](https://github.com/Warzone2100/warzone2100/blob/master/src/terrain_bake.cpp#L107-L137) · [구역 갱신](https://github.com/Warzone2100/warzone2100/blob/master/src/terrain.cpp#L1867-L1897) | 화면 위치와 무관한 원재료를 별도 텍스처로 계산할 수 있다. 지형을 확대해도 원래 보간식을 쓸 수 있는지 확인한다. |
| FreeSO | 정적 구조물과 사물의 색상 및 깊이를 다시 그릴 조건을 분리한다. [정적 표면](https://github.com/riperiperi/FreeSO/blob/master/TSOClient/tso.world/WorldStatic.cs#L47-L75) · [변경 감지](https://github.com/riperiperi/FreeSO/blob/master/TSOClient/tso.world/Model/BlueprintChanges.cs#L55-L87) | 심즈 온라인을 다룬 공개 프로젝트의 사례다. 3D 카메라 회전과 시점에 따라 달라지는 그림자는 매 프레임 갱신한다. |
| OpenRA | 화면에 보이는 행 중 변경한 행의 버텍스 버퍼만 갱신한다. [지형 렌더러](https://github.com/OpenRA/OpenRA/blob/bleed/OpenRA.Game/Graphics/TerrainSpriteLayer.cs#L210-L233) | 형태가 변하는 향신료와 콘크리트 갱신에 참고한다. 현재 계산의 대부분은 픽셀 셰이더에 있으므로 버퍼 갱신은 후순위다. |
| Beyond All Reason의 Recoil | 지형 높이가 변한 구역의 높이 텍스처와 법선, 명암 처리를 함께 갱신한다. [지도 갱신 경로](https://github.com/beyond-all-reason/RecoilEngine/blob/master/rts/Map/SMF/SMFReadMap.cpp#L467-L475) | 가시성, 조명, 점령 상태가 바뀌는 결과는 재사용 범위에서 제외한다. |
| 0 A.D. | 모델과 기본 텍스처, 그리기 기법을 기준으로 정렬해 상태 전환을 줄인다. [모델 묶음 처리](https://github.com/0ad/0ad/blob/master/source/renderer/ModelRenderer.cpp#L510-L530) | 전차와 구조물이 많은 장면의 다음 후보로 남긴다. 투명 부품과 구조물 아래 통행을 위한 스텐실 순서는 그대로 보존해야 한다. |
| Factorio | 개발자가 이전 프레임의 지형을 재사용하면서 발생하는 추가 복사 비용과 개선 방법을 설명했다. [개발 기록](https://www.factorio.com/blog/post/fff-333) | 화면 전체를 매번 복사하면 대역폭이 추가로 필요하다. 무늬의 고정된 값만 재사용하는 방식을 우선 검증한다. |

방식과 적용 조건을 참고했다. 타 프로젝트의 코드와 게임 자료는 배포 파일에 포함하지 않는다.

## 유닛과 건물의 그리기 호출

- Recoil 엔진은 유닛별 변환 행렬과 팔레트 위치를 [인스턴스 자료로 모은다](https://github.com/beyond-all-reason/RecoilEngine/blob/5dc5e16a47d750e2602aa0d01e4f17a9fedf3c79/rts/Rendering/Models/3DModelVAO.cpp#L290-L341). 같은 인덱스 범위를 그리는 항목을 한 명령에 넣고 [여러 명령을 묶어서 제출한다](https://github.com/beyond-all-reason/RecoilEngine/blob/5dc5e16a47d750e2602aa0d01e4f17a9fedf3c79/rts/Rendering/Models/3DModelVAO.cpp#L369-L409).
- OpenD2K 0.0.7도 이미 [모델을 정렬](https://github.com/OpenD2K/opend2k/blob/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2/src/render3d/models.cpp#L4609-L4628)하고 연속되는 모델의 버퍼를 재사용한다. 다만 [본체](https://github.com/OpenD2K/opend2k/blob/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2/src/render3d/models.cpp#L4692-L4735)와 [태양 그림자](https://github.com/OpenD2K/opend2k/blob/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2/src/render3d/models.cpp#L5038-L5059)는 부품마다 변환 값을 넘기고 인스턴스 수를 1로 지정한다.
- 후속 시험은 같은 모델, 동일한 인덱스 범위와 렌더 상태가 연속되는 불투명 부품부터 묶는 방식이다. [SDL의 인스턴스 그리기](https://wiki.libsdl.org/SDL3/SDL_DrawGPUIndexedPrimitives)를 사용할 경우 첫 인스턴스 값을 0으로 두고 변환 행렬과 팔레트 시작 위치를 별도로 넘겨야 여러 API에서 내장 인덱스 의미가 일치한다. [간접 그리기](https://wiki.libsdl.org/SDL3/SDL_DrawGPUIndexedPrimitivesIndirect)는 그리기 명령이 병목으로 확인되면 비교한다.
- 유닛 수를 달리한 각 장면을 같은 시점에 비교해 실제 제출 수, CPU 명령 구성 시간, GPU 완료 시간과 프레임 시간 95백분위수를 측정해야 한다. 움직이는 부품, 건물 출입, 시야 경계와 투명 효과는 순서를 유지한다. 이번 빌드의 성능 수치에는 이 후속 시험이 포함되지 않는다.

## 병목 분리

H5V1 전체 시야 전투를 고정된 시간 간격으로 실행했다. GPU 명령 제출부터 완료 대기까지의 120프레임 평균을 별도의 진단 빌드로 측정했다. 한 요소를 제거하면 명령 배치와 레지스터 사용도 함께 달라질 수 있으므로 아래 값의 차이를 독립적인 구간 시간으로 더할 수 없다. 효과를 제거한 진단용 빌드는 배포하지 않는다.

| 제한한 계산 | 3D 처리 시간 | 해석 |
| --- | ---: | --- |
| 원래 5번 경로 | 22.73ms | 비교 기준 |
| 지도 내부의 지형 재질 전체 | 8.65ms | 가장 큰 개선 여지가 있는 구간 |
| 지형에 비치는 국소 광원 | 22.32ms | 이번 장면에서는 우선순위가 낮음 |
| 지형의 그림자 조회 | 21.60ms | 삭제 시 화질 차이 발생 |
| 지형 무늬 생성 함수의 값을 상수로 대체 | 15.06ms | 무늬를 생성하는 반복 계산이 주요 후보. 출력도 달라져 실제 개선 수치로 사용하지 않음 |

## 셰이더 검증 원칙

- 반복 계산을 조회표로 옮길 때 연산 정밀도와 좌표 범위를 유지한다. [GPU Gems의 조회표 설명](https://developer.nvidia.com/gpugems/gpugems2/part-iv-general-purpose-computation-gpus-primer/chapter-35-gpu-program-optimization) · [NVIDIA 셰이더 최적화 지침](https://developer.nvidia.com/blog/advanced-api-performance-shaders/)
- 안개에 가려진 픽셀의 반환 위치를 미분 연산 앞으로 옮기면 가시 경계의 기울기를 보장하기 어렵다. 전체 픽셀의 미분 조건을 유지한다. [Khronos의 미분 연산 조건](https://docs.vulkan.org/glsl/latest/chapters/builtinfunctions.html)
- 짧은 시험은 후보 선별에만 사용한다. 같은 게임 틱의 픽셀과 명암 경계, 게임 상태를 검사한 뒤 실시간 프레임을 별도로 교차 측정한다.

## 적용한 범위

- 사진 지형에서 향신료 표면 높이를 계산할 때 사용하는 4개의 노이즈 함수에 한해, 같은 격자 꼭짓점에서 반복하던 해시 계산을 재사용한다. 카메라에 따라 달라지는 최종 색과 높이 보간, 그림자, 전장의 안개는 화면을 그릴 때 다시 계산한다.
- H5V1에서 한 번 생성한 751×840 RGBA32F 텍스처의 원시 용량은 약 9.63MiB다. 전체 무늬에 적용한 초기 시험에서는 일부 픽셀에서 RGB 값이 최대 189단계 달라져 폐기했다. 적용 범위를 좁힌 뒤에는 동일한 게임 시점의 4K 화면에서 RGB 차이와 명암 경계를 함께 비교한다.
- 첫 실행에서 모델 검색이 끝난 뒤 별도 그래픽 팩 경로를 지정하면 빈 결과가 남을 수 있었다. 그래픽 팩 폴더가 바뀔 때 기존 변경 번호를 갱신하고, 다음 3D 모델 검색에 즉시 반영한다. 기본 2초 재검색 간격은 유지한다.
