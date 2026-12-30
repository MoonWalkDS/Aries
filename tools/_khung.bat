@echo off
rem Các file .bat khác gọi file này để báo kết quả và giữ cửa sổ mở. Không cần mở trực tiếp.
if "%~1"=="" exit /b 0
setlocal
set "ARIES_FRAME=%~n1"
call %*
set "RC=%errorlevel%"
echo.
echo ============================================================
if "%RC%"=="0" (
  echo [XONG] %ARIES_FRAME%.bat đã chạy xong, không có lỗi.
) else if "%RC%"=="-1073741510" (
  echo [ĐÃ TẮT] Bạn vừa dừng %ARIES_FRAME%.bat.
) else (
  echo [CHƯA XONG] %ARIES_FRAME%.bat dừng giữa chừng, mã %RC%.
  echo Lý do nằm ở các dòng ngay phía trên.
)
echo Nhấn phím bất kỳ để đóng.
pause >nul
exit /b %RC%
