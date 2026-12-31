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
title Aries - Chạy test
echo === Chạy test ===
if not exist ".venv\Scripts\python.exe" (
  echo Chưa cài môi trường. Chạy tools\setup.bat trước.
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
rem Chạy toàn bộ test: Python (pytest) và viewer (node --test).
echo [1/3] Test Python, mỗi dấu chấm là một test đã qua
"%PY%" -m pytest -q || exit /b 1
where node >nul 2>nul || (echo Không thấy Node.js: bỏ qua test giao diện và viewer. & exit /b 0)
echo.
echo [2/3] Test giao diện web
node --test retrieval/tests/settings.test.js retrieval/tests/timeline.test.js retrieval/tests/trash.test.js || exit /b 1
echo.
echo [3/3] Test viewer
if not exist "labeling\label_viewer\node_modules" (echo Chưa cài viewer: bỏ qua. & exit /b 0)
cd labeling\label_viewer
call npm test --silent
