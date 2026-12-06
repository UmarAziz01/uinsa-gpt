@echo off
setlocal enabledelayedexpansion

REM Pindah ke direktori root proyek (satu tingkat di atas folder scripts/)
cd /d "%~dp0.."

echo ========================================================
echo   UINSAGPT - OTOMASI TAHAP 1: DATA COLLECTION (CRAWLER)
echo ========================================================

REM Aktifkan virtual environment jika ada
if exist "venv\Scripts\activate.bat" (
    echo [*] Mengaktifkan virtual environment...
    call "venv\Scripts\activate.bat"
) else (
    echo [!] Folder venv tidak ditemukan, menggunakan Python global...
)

echo.
echo [1/4] Menjalankan BFS Crawler (requests + BeautifulSoup)...
python src/crawler/bfs_crawler.py
if %errorlevel% neq 0 (
    echo [ERROR] BFS Crawler gagal dijalankan! Proses dihentikan.
    pause
    exit /b %errorlevel%
)

echo.
echo [2/4] Menjalankan Crawlee Crawler (crt.sh + BeautifulSoupCrawler)...
python src/crawler/crawlee_uinsa.py
if %errorlevel% neq 0 (
    echo [ERROR] Crawlee Crawler gagal dijalankan! Proses dihentikan.
    pause
    exit /b %errorlevel%
)

echo.
echo [3/4] Menjalankan Scrapy Spider...
python src/crawler/scrapy_uinsa.py
if %errorlevel% neq 0 (
    echo [ERROR] Scrapy Spider gagal dijalankan! Proses dihentikan.
    pause
    exit /b %errorlevel%
)

echo.
echo [4/4] Mengunduh dokumen PDF dari daftar_url_pdf.txt...
python src/crawler/pdf_downloader.py
if %errorlevel% neq 0 (
    echo [ERROR] PDF Downloader gagal dijalankan! Proses dihentikan.
    pause
    exit /b %errorlevel%
)

echo.
echo ========================================================
echo   SELESAI! Seluruh data mentah tersimpan di data\01_raw\
echo   Langkah berikutnya: python scripts\run_build_and_train.py
echo ========================================================
pause