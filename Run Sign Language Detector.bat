@echo off
setlocal
cd /d "%~dp0"

if not exist ".\venv\Scripts\python.exe" (
    echo The project virtual environment was not found.
    echo Rebuild venv before running the detector.
    pause
    exit /b 1
)

".\venv\Scripts\python.exe" ".\classifier_w_audio_output.py"
if errorlevel 1 (
    echo The detector exited with an error.
    pause
)

endlocal
