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
title Aries - Web tìm ảnh
echo === Web tìm ảnh ===
if not exist ".venv\Scripts\python.exe" (
  echo Chưa cài môi trường. Chạy tools\setup.bat trước.
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
rem Mở web truy vấn + nộp DRES ở http://127.0.0.1:8314 (tự dựng chỉ mục nếu chưa có).
if not exist "data\exports\castle_dataset.jsonl" (
  echo Chưa có dữ liệu. Chạy tools\download_data.bat trước.
  exit /b 1
)
if not exist "data\exports\search_index\images.json" (
  echo Chưa có chỉ mục: dựng lần đầu, mất vài phút. Đừng đóng cửa sổ.
  "%PY%" retrieval\build_search_index.py || exit /b 1
)
rem Chế độ lọc: truyền --soft / --hard để bỏ qua câu hỏi; ARIES_FILTER_MODE hợp lệ cũng được dùng lại.
rem Các tham số khác (vd --no-browser) vẫn chuyển nguyên cho web_app.py.
set "FILTER_MODE="
for %%A in (%*) do (
  if /i "%%~A"=="--soft" set "FILTER_MODE=soft"
  if /i "%%~A"=="--hard" set "FILTER_MODE=hard"
)
if not defined FILTER_MODE (
  if /i "%ARIES_FILTER_MODE%"=="soft" set "FILTER_MODE=soft"
  if /i "%ARIES_FILTER_MODE%"=="hard" set "FILTER_MODE=hard"
)
if not defined FILTER_MODE (
  echo Chọn chế độ lọc:
  echo   1. Soft filtering - ảnh khớp bộ lọc tay được cộng điểm, không loại ảnh nào
  echo   2. Hard filtering - ảnh lệch bộ lọc tay bị loại hẳn
  choice /C 12 /N /M "Nhập 1 hoặc 2: "
  if errorlevel 3 exit /b 1
  if not errorlevel 1 exit /b 1
  if errorlevel 2 (
    set "FILTER_MODE=hard"
  ) else (
    set "FILTER_MODE=soft"
  )
)
set "ARIES_FILTER_MODE=%FILTER_MODE%"
echo Chế độ lọc: %FILTER_MODE%.
echo Khi hiện dòng "Sẵn sàng", trình duyệt sẽ tự mở. Giữ cửa sổ này mở khi dùng web.
echo Muốn tắt: nhấn Ctrl+C, rồi gõ Y nếu được hỏi "Terminate batch job".
echo.
"%PY%" retrieval\web_app.py %*
exit /b %errorlevel%
