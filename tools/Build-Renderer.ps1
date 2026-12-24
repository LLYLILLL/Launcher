$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$vs=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\18\BuildTools\Common7\Tools\Launch-VsDevShell.ps1'
& $vs -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
Set-Location -LiteralPath $root
$dxc=(Get-Command dxc.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if(!$dxc){$dxc=Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe'}
& .\.local\portable\python\python.exe -B -X utf8 tools/generate_renderer.py --dxc $dxc
if($LASTEXITCODE){exit $LASTEXITCODE}
& .\.local\portable\python\python.exe -B -X utf8 tools/generate_view.py
if($LASTEXITCODE){exit $LASTEXITCODE}
$out='.local/work/ko007'
$data=Join-Path $root '.local/portable/GruntMods/Dune 2000 Gruntmods Edition 1.6.7/Dune 2000/data'
New-Item -ItemType Directory -Force -Path "$out/fast" | Out-Null
$gameTarget='d2k'
if(Test-Path -LiteralPath 'cmake/Korean.cmake'){
    & .\.local\portable\python\python.exe -B -X utf8 tools/korean_overlay.py
    if($LASTEXITCODE){exit $LASTEXITCODE}
    $gameTarget='d2k-ko'
}
cmake -S .local/upstream -B $out -G Ninja -DCMAKE_BUILD_TYPE=Release -DD2K_FETCH_SDL=ON "-DFETCHCONTENT_SOURCE_DIR_SDL3:PATH=$PWD/.local/SDL3-3.4.20" -DD2K_SERVER=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON -Wno-dev "-DCMAKE_PROJECT_INCLUDE:FILEPATH=$PWD/cmake/Renderer.cmake" "-DD2K_TEST_DATA_DIR:PATH=$data" *> "$out/configure.log"; if ($LASTEXITCODE){Get-Content "$out/configure.log" -Tail 26; exit 1}; cmake --build $out --parallel 7 --target $gameTarget formats_test game_test *> "$out/build.log"; $ec=$LASTEXITCODE;Get-Content "$out/build.log" -Tail 9;if($ec){exit $ec}
$release="$out/release"
New-Item -ItemType Directory -Force -Path $release|Out-Null
$library='.local/portable/OpenD2K-0.0.7-windows-x64/SDL3.dll'
if((Get-FileHash -LiteralPath $library).Hash -ne '5540B8908453697251E19F33BA8A0DD0B1A6A6B6515F409457021C8D6C82970C'){throw '배포용 SDL3 버전 확인 필요'}
# game_test와 직접 실행한 빌드도 배포본과 같은 SDL3 런타임을 사용한다.
$localSdl=Join-Path $out 'SDL3.dll'
if(!(Test-Path -LiteralPath $localSdl) -or
   (Get-FileHash -LiteralPath $localSdl).Hash -ne (Get-FileHash -LiteralPath $library).Hash){
    Copy-Item -LiteralPath $library -Destination $localSdl
}
Copy-Item -LiteralPath "$out/$gameTarget.exe",$library -Destination $release
Get-Date -Format HH:mm:ss
