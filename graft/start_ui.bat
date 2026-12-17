@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PY=C:\Users\Konrad\AppData\Local\Programs\Python\Python311\python.exe
echo Starte WaveQwen3-4B Lokales Web-Interface auf http://127.0.0.1:7860 ...
start "" http://127.0.0.1:7860
"%PY%" -u web_ui.py
pause
