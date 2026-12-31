"""Smoke test pipeline gán nhãn Castle5000 trên Kaggle: 5 ảnh, Qwen2.5-VL-7B."""
import os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
CODE = WORK / "labeling"
OUT = WORK / "labeling_out"
STAGE_FILTER = os.environ.get("SMOKE_STAGES", "detect,faces,reid,annotate,merge").split(",")


def sh(cmd, **kw):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, **kw)


def find_inputs():
    """Tìm thư mục code và ảnh trong /kaggle/input (giải nén nếu Kaggle để nguyên file zip)."""
    root = Path("/kaggle/input")
    sh(f"find {root} -maxdepth 5 | head -60")
    for z in root.rglob("*.zip"):
        target = WORK / "unzipped" / z.stem
        target.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(z).extractall(target)
    mains = [p for base in (root, WORK / "unzipped") if base.exists() for p in base.rglob("main.py")]
    jpgs = [p for base in (root, WORK / "unzipped") if base.exists() for p in base.rglob("09_1574.jpg")]
    assert mains and jpgs, f"không tìm thấy code/ảnh: {mains} {jpgs}"
    return mains[0].parent, jpgs[0].parent


code_src, images = find_inputs()
shutil.copytree(code_src, CODE, dirs_exist_ok=True)
print("code:", code_src, "| images:", images, "|", len(list(images.glob('*.jpg'))), "ảnh")

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh(f"{sys.executable} -c \"import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.device_count())\"")
sh(f"{sys.executable} -m pip install -q insightface einops timm jsonlines bitsandbytes 2>&1 | tail -5")
# onnxruntime (CPU) cài sẵn che mất bản GPU: gỡ cả hai rồi cài lại bản GPU.
sh(f"{sys.executable} -m pip uninstall -y -q onnxruntime onnxruntime-gpu 2>&1 | tail -2; {sys.executable} -m pip install -q onnxruntime-gpu 2>&1 | tail -3")
sh(f"{sys.executable} -c \"import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())\"")
sh(f"{sys.executable} -m pip list 2>/dev/null | grep -i -E '^(torch|transformers|accelerate|insightface|onnxruntime|pydantic|timm|bitsandbytes|numpy) '")

env = dict(os.environ, LABELING_INPUT_IMAGES=str(images), LABELING_OUTPUT_ROOT=str(OUT),
           LABELING_IDENTITY_GALLERY=str(OUT / "identity_gallery"), PYTHONUNBUFFERED="1", TQDM_MININTERVAL="30")
results = {}
for stage in ("detect", "faces", "reid", "annotate", "merge"):
    if stage not in STAGE_FILTER:
        continue
    started = time.time()
    proc = sh(f"{sys.executable} main.py {stage}", cwd=CODE, env=env)
    results[stage] = (proc.returncode, round(time.time() - started, 1))
    print(f"### {stage}: exit={proc.returncode} {results[stage][1]}s", flush=True)
    if stage == "detect" and proc.returncode != 0:
        print("detect lỗi: bỏ qua các stage sau", flush=True)
        break

print("\n===== KẾT QUẢ =====")
for stage, (code, secs) in results.items():
    print(f"{stage:9s} exit={code} {secs}s")
sh(f"find {OUT} -type f | grep -v output_crops | head -80")
sh(f"find {OUT}/output_crops -type f | wc -l")
for f in sorted((OUT / 'logs').glob('failed_*.jsonl')):
    print('---', f.name); print(f.read_text()[:3000])
shutil.rmtree(CODE, ignore_errors=True)   # chỉ giữ kết quả trong output
shutil.rmtree(WORK / "unzipped", ignore_errors=True)
