@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================
echo   MC Skin Forge - 我的世界全自动皮肤工坊 (纯本地零AI)
echo ===================================================
if exist ".venv\Scripts\python.exe" (
    set "PYEXE=.venv\Scripts\python.exe"
) else (
    set "PYEXE=py -3"
)
echo 正在启动本地服务 http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
%PYEXE% -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
pause
