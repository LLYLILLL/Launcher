@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".local\portable\manager\active.json" goto missing
if not exist ".local\portable\UpdateCenter.exe" goto missing
start "" ".local\portable\UpdateCenter.exe"
exit /b 0
:missing
echo 기존 휴대용 설치 폴더가 필요합니다.
pause
exit /b 1
