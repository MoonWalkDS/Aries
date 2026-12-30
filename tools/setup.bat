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
title Aries - Cài môi trường
echo === Cài môi trường ===
rem Cài môi trường: .venv + thư viện Python (torch CUDA nếu có GPU NVIDIA) + viewer + file .env.
echo Cần có mạng. Lần đầu tải vài GB nên có thể mất 10-30 phút tùy mạng. Đừng đóng cửa sổ.
echo.
echo [1/4] Tạo môi trường Python .venv
python -c "import sys" >nul 2>nul || (echo Không thấy Python. Cài Python 3.12 từ python.org, nhớ tick "Add to PATH". & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip -q
echo.
echo [2/4] Cài thư viện Python
where nvidia-smi >nul 2>nul && (
  echo Có GPU NVIDIA: cài torch bản CUDA. Đây là phần tải lâu nhất.
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
)
"%PY%" -m pip install -r requirements.txt || exit /b 1
echo.
echo [3/4] Cài viewer nhãn
where npm >nul 2>nul
if errorlevel 1 (
  echo Không thấy Node.js: bỏ qua viewer. Cài Node 18+ rồi chạy lại tools\setup.bat nếu cần viewer.
) else (
  pushd labeling\label_viewer
  call npm install || echo Không cài được viewer. Web tìm ảnh vẫn dùng được; muốn có viewer thì chạy lại tools\setup.bat.
  popd
)
echo.
echo [4/4] Tạo file .env
if exist ".env" (
  echo Đã có .env, giữ nguyên.
) else (
  copy ".env.example" ".env" >nul || exit /b 1
  echo Đã tạo .env: điền tài khoản DRES vào đó, hoặc sửa trên trang web truy vấn.
)
echo.
echo Bước tiếp theo: đăng nhập Hugging Face theo README, rồi chạy tools\download_data.bat
exit /b 0
