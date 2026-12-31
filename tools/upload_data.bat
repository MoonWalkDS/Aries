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
title Aries - Đẩy dữ liệu lên Hugging Face
echo === Đẩy dữ liệu lên Hugging Face ===
if not exist ".venv\Scripts\python.exe" (
  echo Chưa cài môi trường. Chạy tools\setup.bat trước.
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
rem Chỉ dành cho chủ dữ liệu: đẩy data/ và file máy sinh trong labeling/annotations/ lên Hugging Face (repo công khai).
rem Script hỏi xác nhận trước khi đẩy.
"%PY%" tools\huggingface_data.py upload %*
exit /b %errorlevel%
