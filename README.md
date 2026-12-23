# OpenD2K 3D 렌더러

3D Reimagined의 지형 처리 비용을 줄이고 자연색 모드의 국소 대비를 보완합니다.

[한국어판 설치](https://github.com/LLYLILLL/OpenD2K-Korean) · [렌더러 배포](https://github.com/LLYLILLL/OpenD2K-Renderer/releases) · [프레임 측정값](benchmarks/renderer.json) · [재현과 한계](VALIDATION.md)

[OpenD2K 0.0.7](https://github.com/OpenD2K/opend2k/tree/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2)에 적용하는 실험적 변경입니다. 원본 엔진과 게임 자료는 별도로 준비합니다. 실행용 패키지는 한국어판과 함께 빌드했으며, 소스의 지형 처리 알고리즘은 한국어 번역 자료를 사용하지 않습니다.

## 6번 업데이트 · 4K 실시간 성능

향신료 지형의 미세한 굴곡을 그릴 때 반복하던 계산을 줄였습니다. 처음 실행할 때 별도 폴더의 3D 그래픽 팩을 놓치던 문제도 수정했습니다.

| 하코넨 5번 임무 | 5번 FPS | 6번 FPS | 변화 | 프레임 시간 95백분위수(ms) |
| --- | ---: | ---: | ---: | ---: |
| 전투 · 전체 시야 | 39.84 | 41.45 | +4.0% | 27.74 → 26.51 |
| 기지 · 전장의 안개 | 102.47 | 103.09 | +0.6% | 10.59 → 10.39 |
| 전투 · 이동과 회전 | 51.10 | 53.07 | +3.9% | 25.34 → 24.20 |

RTX 3080, Vulkan, 3840×2160 렌더링 배율 100%에서 같은 실행 파일의 두 경로를 교대로 실행했습니다. 기지의 차이는 작습니다. 원격 디스플레이에서 측정한 게임 내부 프레임입니다. 아래 5번 기록과 측정 시점이 달라 절대 수치를 직접 비교할 수 없습니다. [실행별 편차와 GPU 대기 시간](VALIDATION.md) · [RTS 렌더링 조사](RESEARCH.md)

## 5번 업데이트 · 이전 측정

RTX 3080에서 같은 실행 파일로 4번의 연산 경로와 새 경로를 교대로 실행했습니다. 시야, 그림자, 재질, 입자 애니메이션과 선명도 설정은 그대로입니다.

| 하코넨 5번 임무 | 4번 FPS | 5번 FPS | 변화 | 프레임 시간 95백분위수(ms) |
| --- | ---: | ---: | ---: | ---: |
| 전투 · 전체 시야 | 25.5 | 28.6 | +12.1% | 53.56 → 48.58 |
| 기지 · 전장의 안개 | 58.8 | 62.8 | +6.8% | 23.41 → 22.44 |
| 전투 · 카메라 이동과 회전 | 30.3 | 34.8 | +15.0% | 45.44 → 39.24 |

해상도는 3840×2160, 렌더링 배율은 100%입니다. 원격 디스플레이에서 렌더러가 처리한 프레임을 측정했습니다. 각 값은 두 번의 실행 평균입니다. [조건과 편차](VALIDATION.md) 및 [4번 측정 기록](benchmarks/renderer-v4.json)을 함께 참고하십시오. 다른 장치에서의 성능은 달라질 수 있습니다.

## 변경 원리

- **향신료 무늬** · 6번부터 지도 내부의 고정된 노이즈 값을 32비트 부동소수점 텍스처에 미리 계산합니다. H5V1에서 약 9.63MiB가 필요합니다. 텍스처 생성이 불가능하거나 지도가 지원 크기를 넘으면 기존 계산을 사용합니다. 보간, 그림자, 시야와 애니메이션은 원래 주기로 계산합니다.
- **지형** · 픽셀 미분 계산을 마친 뒤 완전히 가려진 픽셀만 불투명한 검은색으로 반환합니다. 깊이와 부드러운 시야 경계는 유지합니다. 단일 밉맵의 향신료 지형은 레벨 0을 지정합니다.
- **지도 내부** · Vulkan에서 Reimagined, 자연색과 사진 지형이 모두 켜지면 해당 조합에 맞춰 미리 컴파일한 셰이더를 사용합니다. 전장의 안개 유무에 따라 두 경로로 나눕니다.
- **지도 외곽과 다른 설정** · 맵 바깥의 모래와 암석에는 기존 지형 셰이더를 유지합니다. 위에서 내려다보는 지형 생성, 사진 지형 해제, Direct3D 설정에서도 4번 경로를 사용합니다.
- **선명도** · 자연색 보정 단계에서 인접한 네 픽셀을 비교합니다. 명도 변화와 외곽선을 제한하고 강한 경계는 보정량을 낮춥니다.
- **호환성** · 5번의 지도 내부 전용 셰이더를 만들 수 없으면 4번 경로로 돌아갑니다. 설치할 때 메뉴와 3D 임무 기동, 한국어 로딩, 기본 최적화 셰이더를 확인합니다.

## 빌드

Windows x64와 PowerShell 7을 기준으로 합니다. Visual Studio 18 C++ Build Tools, Windows SDK의 dxc, CMake, Ninja, Git이 필요합니다. 다음은 한국어판 통합 빌드 예시입니다.

```powershell
git clone https://github.com/LLYLILLL/OpenD2K-Korean.git build-ko
git clone https://github.com/LLYLILLL/OpenD2K-Renderer.git renderer
Copy-Item renderer/tools/* build-ko/tools/
Copy-Item renderer/cmake/Renderer.cmake build-ko/cmake/
Set-Location build-ko
git -c core.autocrlf=true clone --branch v0.0.7 --depth 1 https://github.com/OpenD2K/opend2k.git .local/upstream
git -C .local/upstream rev-parse HEAD
```

기준 커밋은 `b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2`입니다. 소스 지문에 Windows 줄바꿈이 포함됩니다. 버전 차이로 중단되면 소스와 셰이더 변경 사항을 먼저 확인하십시오.

| 위치 | 준비할 파일 |
| --- | --- |
| `.local/portable/` | [한국어판 설치 안내](https://github.com/LLYLILLL/OpenD2K-Korean#처음-설치하는-경우)의 게임 자료와 관리 도구에 포함된 Python 3.13 |
| `.local/SDL3-3.4.20/` | SDL 3.4.20 소스 트리 |
| `.local/tooling/glslang-16.6.0/bin/glslang.exe` | glslang 16.6.0 실행 파일 |

`./tools/Build-Renderer.ps1`을 실행합니다. 생성된 소스와 결과는 `.local/work/`에 있으며 실행 파일은 `.local/work/ko007/release/d2k-ko.exe`입니다. 렌더러만 빌드하려면 이 저장소에서 같은 의존성을 준비하고 한국어 소스 없이 스크립트를 실행합니다. 이 경우 대상은 `d2k.exe`입니다. 결과는 로컬 시험용이며 배포 서명이 필요한 관리 도구에는 직접 설치할 수 없습니다.

코드와 빌드 스크립트는 [GPL-3.0-or-later](LICENSE)를 따릅니다. [OpenD2K 원본](https://github.com/OpenD2K/opend2k/tree/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2)과 [한국어 통합 소스](https://github.com/LLYLILLL/OpenD2K-Korean)도 함께 확인하십시오. [별도 에셋 안내](LICENSE-ART.md) · [추가 허가](LICENSE-EXCEPTION.md)
