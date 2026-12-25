# 소스와 호환 조건

이 프로젝트는 기존 휴대용 한국어판 전용입니다. OpenD2K와 GruntMods의 공식 제품이 아니며 양측의 설치 관리자나 업데이트 서비스를 변경하지 않습니다. 호환 대상은 Windows x64, OpenD2K 0.0.7과 GruntMods 1.6.7 자료를 갖춘 6~11번 휴대용 설치본입니다. 임의로 수정한 원본 자료는 파일 검사에서 거부될 수 있습니다.

## 런처

`tools/UpdateCenter.cs`는 창과 서명 확인을 담당합니다. `tools/portable.py`는 별도 설치 폴더에 검증된 파일을 준비하고 실제 실행 결과에 따라 활성 버전을 결정합니다. `tools/github_channel.py`는 이 저장소의 정식 배포 하나에서 두 파일을 찾습니다. 새로 컴파일한 관리 도구는 이 주소만 사용합니다.

기존 6번 도구의 최신 버전 확인은 한국어 패치 배포 경로에 고정되어 있습니다. 이를 위해 같은 서명 파일을 해당 경로에도 제공합니다. 기존 파일 이름과 태그는 구버전 호환에 필요합니다. 관리 프로그램과 원본 설치는 패치 대상에 포함되지 않습니다.

관리 창은 .NET Framework 4.8의 C# 컴파일러로 빌드할 수 있습니다. 검증 대상과 배포 원본을 분리하려면 별도 작업 사본을 사용하십시오.

```powershell
New-Item -ItemType Directory -Path build -Force | Out-Null
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /codepage:65001 /out:build\UpdateCenter.exe /r:System.Windows.Forms.dll /r:System.Drawing.dll tools\UpdateCenter.cs
```

관리 창은 `.local/portable/UpdateCenter.exe`에서 폴더 내 Python 3.13과 루트의 `tools`를 사용합니다. 내장 Python의 모듈 검색 경로에 `../../../tools`가 필요합니다. 공개키는 `tools/release-public.xml`에 있습니다. 배포자 전용 서명키는 제공하지 않습니다.

## 12번 실행 모듈 재현

엔진 변경분은 [기준 소스](https://github.com/OpenD2K/opend2k/tree/b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2)와 [한국어 소스](https://github.com/LLYLILLL/OpenD2K-Korean/tree/ko-12)에 적용합니다. 원본 저작권과 [GPL 라이선스](LICENSE), [추가 허가](LICENSE-EXCEPTION.md)를 따릅니다. 원작 게임 자료와 별도 에셋은 각 권리자의 자료입니다.

Windows x64, PowerShell 7, Visual Studio 18 C++ Build Tools, Windows SDK와 dxc, CMake, Ninja, Git을 사용합니다. 다음은 개발용 작업 폴더를 준비하는 예입니다.

```powershell
git clone --branch ko-12 https://github.com/LLYLILLL/OpenD2K-Korean.git build-ko
git clone --branch render-12 https://github.com/LLYLILLL/Launcher.git launcher-src
Copy-Item launcher-src/components build-ko/ -Recurse
Copy-Item launcher-src/tools/Build-Renderer.ps1,launcher-src/tools/generate_renderer.py,launcher-src/tools/generate_view.py,launcher-src/tools/world_material.py,launcher-src/tools/test_world_material.py build-ko/tools/
Copy-Item launcher-src/cmake/Renderer.cmake build-ko/cmake/
Set-Location build-ko
git -c core.autocrlf=true clone --branch v0.0.7 --depth 1 https://github.com/OpenD2K/opend2k.git .local/upstream
git -C .local/upstream rev-parse HEAD
```

기준 커밋은 `b46ca2504b9ae0bc8c8cc1977cd97715ada5a1b2`입니다. 기준 소스의 파일 지문에는 Windows 줄바꿈이 포함됩니다. 별도로 준비한 다음 항목이 있어야 합니다.

| 위치 | 항목 |
| --- | --- |
| `.local/portable/` | 호환되는 휴대용 설치 자료와 내장 Python 3.13 |
| `.local/SDL3-3.4.20/` | SDL 3.4.20 소스 트리 |
| `.local/tooling/glslang-16.6.0/bin/glslang.exe` | glslang 16.6.0 |

`./tools/Build-Renderer.ps1`을 실행합니다. 패치는 별도 작업 폴더의 파일에만 적용됩니다. 생성된 실행 파일은 `.local/work/ko007/release/d2k-ko.exe`입니다. 직접 빌드한 실행 파일에는 배포 서명이 없습니다. 기존 설치의 서명 검사를 해제하지 마십시오.

## 지형 재질 캐시

지도의 XZ 좌표를 기준으로 노이즈 격자의 각 셀에 두 행의 시작값과 가로 변화량을 저장합니다. 각 픽셀의 원래 좌표에서 보간합니다. 고주파수 무늬와 시점에 따라 달라지는 음영, 자원 분포는 현재 프레임에서 처리합니다. 표는 지도에서 지형 텍스처를 준비할 때 한 번 생성하고 지형을 해제할 때 함께 반환합니다.

기존 스파이스 굴곡 격자의 아래에 같은 크기의 RGBA32F 영역을 추가합니다. 두 영역은 같은 텍스처와 바인딩을 공유합니다. 활성화에는 NVIDIA Vulkan과 기존 지형 격자, 사진 지형, 자연색, 3D Reimagined 설정이 필요합니다. 고정 시점에서 완성된 표면을 재사용할 수 있으면 그 경로가 우선합니다. 셰이더 또는 텍스처 준비에 실패하면 기존 경로가 유지됩니다.

빌드 후 생성한 두 지형 셰이더와 격자 좌표를 검사합니다.

```powershell
& .\.local\portable\python\python.exe -B -X utf8 tools/test_world_material.py
```

진단 시 해당 프로세스에서 환경 변수 `D2K_NO_WORLD_CACHE`에 `1`을 설정하면 새 월드 재질 캐시만 비활성화됩니다. 기존 고정 시점 캐시와 스파이스 굴곡 격자는 유지됩니다. 비교가 끝난 뒤에는 해당 변수가 없는 새 프로세스에서 실행하십시오.

## 모델 및 효과 처리

`tools/generate_view.py`는 기준 소스의 `model_pbr_fs`에서 불투명 모델에만 쓰는 셰이더를 생성합니다. 원본의 미프맵을 포함한 색상 텍스처와 정점 속성을 검사합니다. 반투명, 건설, 파편, 실루엣 및 보행 구역처럼 픽셀을 잘라낼 수 있는 그리기 명령에는 기존 처리를 사용합니다. 추가 파이프라인을 생성할 수 없는 경우에도 기존 재질 경로가 유지됩니다.

한 프레임에 효과 사각형이 768개 이상이면 정점 데이터를 재사용할 수 있습니다. 이전 정점과 바이트 단위로 일치할 때만 해당 버퍼 위치를 사용합니다. 그리기 순서와 텍스처 묶음은 매 프레임의 인덱스로 지정합니다. 버퍼 크기가 바뀌거나 프레임을 취소하면 이전 위치를 폐기합니다.

두 최적화는 기본 최적화가 활성화된 NVIDIA Vulkan에서 동작합니다. 비교할 때는 시험 프로세스에서 `D2K_NO_SOLID`를 `1`로 설정해 모델 최적화를, `D2K_NO_RESIDENT`를 `1`로 설정해 효과 재사용을 끌 수 있습니다. 원래 설정으로 돌아가려면 해당 변수를 제거하고 다시 실행하십시오.
