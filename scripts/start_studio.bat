@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

echo ============================================
echo   POD Extractor AI - Khoi dong ung dung
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay Python tren PATH.
    echo Hay cai Python 3.11+ tu https://www.python.org/downloads/
    echo va nho tich chon "Add Python to PATH" khi cai dat.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Tao moi truong ao that bai.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Da co moi truong ao .venv
)

echo [2/3] Dang cai dat / kiem tra thu vien ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo [LOI] Cai dat thu vien that bai. Kiem tra ket noi mang.
    pause
    exit /b 1
)

echo [3/3] Dang khoi dong server tai http://127.0.0.1:8100 ...
echo.
echo   - Giao dien : http://127.0.0.1:8100
echo   - Tai lieu API: http://127.0.0.1:8100/docs
echo   - Nhan Ctrl+C de dung server.
echo.

start "" /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8100"

".venv\Scripts\python.exe" -m uvicorn pod_studio.main:app --host 127.0.0.1 --port 8100

pause
