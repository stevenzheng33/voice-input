@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 创建虚拟环境...
python -m venv venv

echo 安装 PyTorch (CUDA 12.8, RTX 5080)...
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128

echo 安装其他依赖...
venv\Scripts\pip install -r requirements.txt

echo.
echo 完成！运行 run.bat 启动语音输入。
pause
