@echo off
cd /d "%~dp0"

echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: python not found. Install from https://python.org and check "Add to PATH".
    pause
    exit /b 1
)

echo Installing PyTorch (CUDA 12.8)...
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128

echo Installing other dependencies...
venv\Scripts\pip install -r requirements.txt

echo.
echo Done! Run run.bat to start.
pause
