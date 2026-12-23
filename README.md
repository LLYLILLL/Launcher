# OpenD2K 3D 렌더러

**완전히 가려진 지형의 재질과 조명 계산을 줄이고, 자연색 모드에서 지형과 유닛의 국소 대비를 보완합니다.**

[한국어판 설치](https://github.com/LLYLILLL/OpenD2K-Korean) · [렌더러 배포](https://github.com/LLYLILLL/OpenD2K-Renderer/releases) · [프레임 측정값](benchmarks/renderer.json) · [재현과 한계](VALIDATION.md)

[OpenD2K 0.0.7](https://github.com/OpenD2K/opend2k/tree/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2)에 적용하는 실험적 변경입니다. 원본 엔진과 게임 자료는 별도로 준비합니다. 실행용 패키지는 한국어판과 함께 빌드했으며, 소스의 지형 처리 알고리즘은 한국어 번역 자료를 사용하지 않습니다.

## 3D 성능

RTX 3080과 Vulkan에서 기존 셰이더와 최적화·선명도 보정을 같은 실행 파일로 교차 측정했습니다. 아래 값은 조건별 두 번의 평균입니다.

| 해상도와 장면 | 기본 셰이더 | 최적화 적용 | 차이 |
| --- | ---: | ---: | ---: |
| 3840×2160 · 하코넨 5번 임무, 전장의 안개 | 36.3 FPS | 78.5 FPS | 2.16배 |
| 3840×2160 · 같은 위치, 전체 시야 | 34.7 FPS | 34.5 FPS | −0.7% |
| 1920×1000 · 하코넨 첫 임무, 전장의 안개 | 173.1 FPS | 264.5 FPS | 1.53배 |
| 1920×1000 · 같은 위치, 전체 시야 | 185.7 FPS | 192.1 FPS | +3.5% |

가려진 지형이 넓을수록 생략할 수 있는 계산이 많습니다. **전체 시야에서는 두 해상도 모두 측정 범위가 겹쳤습니다.** 공개된 지형이나 유닛이 대부분인 장면에서도 같은 폭으로 빨라질지는 확인되지 않았습니다. [측정 조건과 편차](VALIDATION.md)를 참고하십시오.

## 변경 원리

- **지형** · 픽셀 미분 계산을 마친 뒤 완전히 가려진 픽셀만 불투명한 검은색으로 반환합니다. 깊이와 부드러운 시야 경계는 유지합니다. 단일 밉맵의 향신료 지형은 레벨 0을 지정합니다.
- **전체 시야** · 안개가 없으면 기본 지형 파이프라인을 사용합니다. 첫 후보에서 이 조건의 속도가 떨어져 별도 경로로 분리했습니다.
- **선명도** · 자연색 보정 단계에서 인접한 네 픽셀을 비교합니다. 명도 변화와 외곽선을 제한하고 강한 경계는 보정량을 낮춥니다.
- **호환성** · 원본 셰이더를 같은 실행 파일에 남깁니다. 새 셰이더를 만들 수 없으면 기존 경로를 사용하며, 설치 검사는 최적화 실패를 감지하면 전환을 보류합니다.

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
