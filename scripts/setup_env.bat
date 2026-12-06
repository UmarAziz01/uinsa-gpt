@echo off
setlocal

REM Pindah ke direktori root proyek (D:\Aziz\UINSA-GPT-OLD)
cd /d "%~dp0.."

echo ========================================================
echo   UINSAGPT - INISIASI VIRTUAL ENVIRONMENT (WINDOWS)
echo ========================================================

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Membuat virtual environment di folder venv...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Gagal membuat venv. Pastikan Python sudah terinstal dan masuk PATH.
        pause
        exit /b %errorlevel%
    )
) else (
    echo [1/3] Folder venv sudah tersedia, melewati pembuatan venv...
)

echo.
echo [2/3] Memperbarui pip di dalam venv...
venv\Scripts\python.exe -m pip install --upgrade pip

echo.
echo [3/3] Menginstal seluruh dependency dari requirements.txt...
venv\Scripts\python.exe -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Terjadi kegagalan saat menginstal library dari requirements.txt.
    pause
    exit /b %errorlevel%
)

echo.
echo ========================================================
echo   SETUP SELESAI! Environment venv siap digunakan.
echo   Langkah berikutnya: .\scripts\run_crawlers.bat
echo ========================================================
pause