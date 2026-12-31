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
rem Mở web truy vấn + nộp DRES ở http://127.0.0.1:8314 (final pipeline).
if not exist "metadata\metadata.json" (
  echo Chưa có metadata. Chạy tools\build_index.bat trước.
  exit /b 1
)
set "NO_QWEN="
if not exist "models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" set "NO_QWEN=1"
if not exist "llama.cpp\llama-server.exe" set "NO_QWEN=1"
if defined NO_QWEN (
  echo Không thấy Qwen 4B hoặc llama.cpp: web vẫn chạy, nhưng tách đề theo luật và kết quả kém hơn.
  echo Muốn dùng Qwen thì tải theo bước 4, phần Cài đặt trong README.
  echo.
)
set "FIRST_RUN="
if not exist "data\cache\final_retrieval\det_boxes_crowdfix100_yolo26x.json" set "FIRST_RUN=1"
if not exist "data\cache\final_retrieval\person_crop_combined_yolo26x.npz" set "FIRST_RUN=1"
if defined FIRST_RUN (
  echo Lần chạy đầu: phải quét 5.000 ảnh để tạo chỉ mục người. Việc này lâu, đừng đóng cửa sổ.
  "%PY%" retrieval\query.py "Một người đang mở tủ lạnh trong bếp." --top 1 || exit /b 1
  echo.
)
echo Khi hiện dòng "Sẵn sàng", trình duyệt sẽ tự mở. Giữ cửa sổ này mở khi dùng web.
echo Muốn tắt: nhấn Ctrl+C, rồi gõ Y nếu được hỏi "Terminate batch job".
echo.
"%PY%" retrieval\web_app.py %*
