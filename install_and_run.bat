@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================================
echo   MC Skin Forge - 抖音玩家小白一键安装与启动脚本 (零AI)
echo =========================================================
echo.

where py >nul 2>nul
if %errorlevel% neq 0 (
    where python >nul 2>nul
    if %errorlevel% neq 0 (
        echo [未检测到 Python] 请先安装 Python 3.10 或以上版本：
        echo   https://www.python.org/downloads/
        echo   安装时务必勾选 "Add python.exe to PATH" ！
        echo.
        pause
        exit /b 1
    )
    set "BASE_PY=python"
) else (
    set "BASE_PY=py -3"
)

if not exist ".venv\Scripts\python.exe" (
    echo [步骤 1/3] 首次运行：正在创建隔离虚拟环境 .venv ...
    %BASE_PY% -m venv --system-site-packages .venv
    if %errorlevel% neq 0 (
        echo 虚拟环境创建失败，请检查 Python 安装是否完整。
        pause
        exit /b 1
    )
)

echo [步骤 2/3] 正在校验/安装核心依赖（使用国内清华镜像极速下载）...
.venv\Scripts\python.exe -c "import fastapi, uvicorn, cv2, PIL, numpy, scipy" >nul 2>nul
if %errorlevel% neq 0 (
    .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if %errorlevel% neq 0 (
        echo 镜像安装失败，尝试默认源安装...
        .venv\Scripts\python.exe -m pip install -r requirements.txt
    )
)

echo [步骤 3/3] 启动完成！正在打开浏览器 http://127.0.0.1:8765 ...
echo 提示：如需手机同 Wi-Fi 访问，请运行 start_lan.bat
echo.
start "" http://127.0.0.1:8765
.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8765
pause
