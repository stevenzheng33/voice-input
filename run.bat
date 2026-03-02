@echo off
chcp 65001 >nul
cd /d "%~dp0"
call venv\Scripts\activate
python voice_input.py
pause
