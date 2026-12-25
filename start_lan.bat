@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================================
echo   MC Skin Forge - 手机局域网直传模式 (同一 Wi-Fi 可打开)
echo =========================================================
if exist ".venv\Scripts\python.exe" (
    set "PYEXE=.venv\Scripts\python.exe"
) else (
    set "PYEXE=py -3"
)
for /f "tokens=*" %%i in ('%PYEXE% -c "import socket; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); print(s.getsockname()[0]); s.close()" 2^>nul') do set "LAN_IP=%%i"
echo.
echo   电脑访问：http://127.0.0.1:8765
if defined LAN_IP (
    echo   手机访问：http://%LAN_IP%:8765  ^(手机连同一个 Wi-Fi 在浏览器打开即可上传自拍！^)
)
echo.
start "" http://127.0.0.1:8765
%PYEXE% -m uvicorn backend.server:app --host 0.0.0.0 --port 8765
pause
