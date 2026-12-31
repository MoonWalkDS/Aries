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
if not exist "data\exports\castle_dataset.jsonl" (
  echo Chưa có dữ liệu. Chạy tools\download_data.bat trước.
  exit /b 1
)
set "ARIES_OPENAI_QUERY_REWRITE="
echo Chọn bộ tách truy vấn:
echo   1. SLM local - Qwen 4B
echo   2. OpenAI - GPT-6.2 Sol
echo   3. OpenAI - GPT-6.2 Sol + viết lại theo metadata (thử nghiệm)
echo   4. Theo luật - không cần tải model hay API key
choice /C 1234 /N /M "Nhập 1, 2, 3 hoặc 4: "
if errorlevel 5 exit /b 1
if not errorlevel 1 exit /b 1
if errorlevel 4 (
  set "ARIES_QUERY_PARSER=rule"
) else if errorlevel 3 (
  set "ARIES_QUERY_PARSER=openai"
  set "ARIES_OPENAI_QUERY_REWRITE=1"
) else if errorlevel 2 (
  set "ARIES_QUERY_PARSER=openai"
) else (
  set "ARIES_QUERY_PARSER=slm"
)
rem Mở web truy vấn + nộp DRES ở http://127.0.0.1:8314 (tự dựng chỉ mục nếu chưa có).
if not exist "data\exports\search_index\images.json" (
  echo Chưa có chỉ mục: dựng lần đầu, mất vài phút. Đừng đóng cửa sổ.
  "%PY%" retrieval\build_search_index.py || exit /b 1
)
echo Khi hiện dòng "Sẵn sàng", trình duyệt sẽ tự mở. Giữ cửa sổ này mở khi dùng web.
echo Muốn tắt: nhấn Ctrl+C, rồi gõ Y nếu được hỏi "Terminate batch job".
echo.
"%PY%" retrieval\web_app.py %*
