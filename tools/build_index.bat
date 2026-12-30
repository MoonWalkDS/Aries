@echo off
chcp 65001 >nul
setlocal
rem _khung.bat gọi lại file này rồi báo kết quả và giữ cửa sổ mở.
if "%ARIES_FRAME%"=="%~n0" goto main
call "%~dp0_khung.bat" "%~f0" %*
exit /b %errorlevel%
:main
rem File nằm trong tools/: mọi lệnh chạy từ gốc repo.
cd /d "%~dp0.."
title Aries - Tạo chỉ mục
echo === Tạo chỉ mục ===
if not exist ".venv\Scripts\python.exe" (
  echo Chưa cài môi trường. Chạy tools\setup.bat trước.
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
rem Dựng lại metadata cho final pipeline và chỉ mục legacy (data/exports/search_index/) sau khi caption hoặc nhãn đổi.
rem Bản dịch caption đã có được giữ trong cache translations.jsonl, nên chạy lại nhanh.
if not exist "data\exports\castle_dataset.jsonl" (
  echo Chưa có dữ liệu. Chạy tools\download_data.bat trước.
  exit /b 1
)
echo [1/2] Tạo metadata.json
"%PY%" retrieval\build_metadata.py || exit /b 1
echo.
echo [2/2] Tạo chỉ mục của engine cũ, có thể mất vài phút
"%PY%" retrieval\build_search_index.py
exit /b %errorlevel%
