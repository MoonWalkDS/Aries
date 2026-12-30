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
title Aries - Viewer duyệt nhãn
echo === Viewer duyệt nhãn ===
rem Mở viewer duyệt nhãn ở http://127.0.0.1:5173.
where node >nul 2>nul || (echo Không thấy Node.js. Cài Node 18+ rồi chạy tools\setup.bat. & exit /b 1)
if not exist "labeling\label_viewer\node_modules" (echo Chưa cài viewer. Chạy tools\setup.bat trước. & exit /b 1)
if not exist "labeling\annotations\enriched" (echo Chưa có labeling\annotations\enriched. Chạy tools\download_data.bat trước. & exit /b 1)
echo Trình duyệt sẽ tự mở sau vài giây. Giữ cửa sổ này mở khi dùng viewer. Muốn tắt: nhấn Ctrl+C.
echo.
rem Chờ khoảng 3 giây cho server lên rồi mới mở trình duyệt.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:5173"
node labeling\label_viewer\server.js
