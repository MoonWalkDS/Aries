@echo off
chcp 65001 >nul
setlocal
rem File nằm trong tools/: mọi lệnh chạy từ gốc repo.
cd /d "%~dp0.."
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
if not exist "data\cache\final_retrieval\det_boxes_crowdfix100_yolo26x.json" (
  echo Chưa có cache detection YOLO26x. Copy từ bản chốt vào data\cache\final_retrieval\.
  exit /b 1
)
if not exist "data\cache\final_retrieval\person_crop_combined_yolo26x.npz" (
  echo Chưa có cache crop SigLIP2. Copy từ bản chốt vào data\cache\final_retrieval\.
  exit /b 1
)
if not exist "models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" (
  echo Chưa có model parser Qwen-4B trong models\Qwen-4B\.
  exit /b 1
)
"%PY%" retrieval\web_app.py %*
