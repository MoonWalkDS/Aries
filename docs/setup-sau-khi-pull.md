# Hướng dẫn chạy sau khi pull nhánh final retrieval

Tài liệu này dành cho người pull nhánh này về máy mới. Repo chỉ chứa **code + nhãn người duyệt**; ảnh, model, cache, metadata, `.env`, `.venv` đều bị `.gitignore` nên **không có trong git**. Thiếu bất kỳ nhóm nào dưới đây thì web có thể không chạy, hoặc chạy nhưng chất lượng/kết quả không giống bản chốt.

## 1. `.gitignore` hiện tại đã đủ chưa?

**Đủ cho các file dư thừa đang có trong working tree.** Kết quả `git status --short --ignored` cho thấy các nhóm sau đã bị bỏ qua đúng:

| Nhóm | Pattern trong `.gitignore` | Ghi chú |
|---|---|---|
| Dữ liệu, cache, log chạy | `data/` | Ảnh gốc, `data/exports`, `data/cache/final_retrieval`, `data/runtime/search_logs` |
| Model và parser local | `models/`, `llama.cpp/` | `yolo26x.pt`, SigLIP2, GGUF Qwen3-4B, `llama-server.exe` |
| Metadata sinh ra | `metadata/` | `metadata/metadata.json` không đi cùng git, dễ gây lỗi nhất |
| Môi trường/bí mật | `.venv/`, `.env` | Không commit mật khẩu DRES/token HF |
| File sinh Python/Node | `__pycache__/`, `.pytest_cache/`, `labeling/label_viewer/node_modules/` | Bao gồm mọi `__pycache__` ở nhánh con |
| File máy sinh trong labeling | `labeling/annotations/enriched/`, `*.npz`, `*.html`, `label_studio_*`, ... | Nhãn người duyệt vẫn nằm trong git |
| Archive | `*.zip` | Các gói tải/upload HF |

Có thể thêm các pattern tùy chọn nếu máy bạn sinh ra chúng (hiện repo chưa có):

```gitignore
.DS_Store
.idea/
.vscode/
*.log
```

Không cần chỉnh `.gitignore` để chạy; chỉ cần hiểu rằng **các file bị ignore phải tự chuẩn bị lại**.

## 2. Sau khi pull có gì, thiếu gì?

### Có sẵn trong git

- `retrieval/`: toàn bộ code final pipeline, UI, benchmark, test.
- `submission/`: `fetch_task.py`, `submit_task.py`.
- `labeling/`: pipeline gán nhãn, caption, viewer, định nghĩa nhãn, nhãn người duyệt.
- `tools/`: `.bat` setup/download/run/build/test.
- `docs/`, `README.md`, `requirements.txt`, `.env.example`, `.gitignore`, `pytest.ini`.

### Phải tự chuẩn bị

| Mục | Đường dẫn mong đợi | Lấy ở đâu | Bắt buộc? |
|---|---|---|---|
| Môi trường Python | `.venv/` | `tools\setup.bat` | Có |
| Cấu hình local | `.env` | `copy .env.example .env`, rồi điền | Có |
| Ảnh gốc | `data/dataset/images/`, hoặc thư mục khác khai báo trong `FINAL_DATASET_DIR` | `tools\download_data.bat --images download`, hoặc `--images <đường dẫn ảnh có sẵn>` | Có |
| Nhãn/dữ liệu trung gian | `data/exports/`, `labeling/annotations/enriched/` | `tools\download_data.bat` từ HF `DS314/img314` | Có nếu tự sinh metadata |
| Metadata | `metadata/metadata.json` | `tools\build_index.bat`, hoặc copy từ bản chốt | Có; `tools\run_app.bat:13` kiểm tra file này |
| YOLO26x | `models/yolo26x.pt` | Copy từ bản chốt / nguồn model nội bộ | Có nếu tự sinh cache box; không bắt buộc nếu đã copy cache chốt |
| SigLIP2 | `models/siglip2-so400m-patch16-256/` | Copy từ bản chốt / nguồn model nội bộ | Có, luôn được nạp lúc khởi động (`retrieval/final_search.py:113`) |
| Parser Qwen3-4B GGUF | `models/Qwen-4B/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | Copy từ bản chốt | Có nếu muốn parser LLM; nếu thiếu thì fallback parser luật |
| llama.cpp binary | `llama.cpp/llama-server.exe` | Copy từ bản chốt | Có nếu muốn parser LLM; nếu thiếu thì fallback parser luật |
| Cache detection | `data/cache/final_retrieval/det_boxes_crowdfix100_yolo26x.json` | Copy từ bản chốt, hoặc để engine tự sinh | `tools\run_app.bat:17` kiểm tra |
| Cache crop embedding | `data/cache/final_retrieval/person_crop_combined_yolo26x.npz` | Copy từ bản chốt, hoặc để engine tự sinh | `tools\run_app.bat:21` kiểm tra |
| Cache parse query | `data/cache/final_retrieval/parsed_queries_crowdfix100.jsonl` | Copy từ bản chốt | Không bắt buộc nhưng rất nên có |
| Tài khoản DRES | `.env` hoặc web UI | Điền `DRES_USERNAME`, `DRES_PASSWORD`, `DRES_EVALUATION_ID`, `DRES_SESSION_ID` | Có nếu cần kéo/nộp bài |

## 3. Các bước làm trên máy mới

Chạy mọi lệnh từ gốc repo (`E:\Aries` hoặc nơi bạn clone), trừ khi ghi rõ khác.

### Bước 1 — Cài môi trường

```powershell
.\tools\setup.bat
```

Script tạo `.venv`, cài `requirements.txt`, cài torch CUDA nếu có NVIDIA, cài viewer nếu có Node.js, và copy `.env.example` → `.env` nếu `.env` chưa tồn tại.

Yêu cầu: Python 3.12 đã thêm vào PATH; Node.js 18+ nếu cần viewer.

### Bước 2 — Đăng nhập Hugging Face

```powershell
.venv\Scripts\hf.exe auth login
```

Hoặc điền `HF_TOKEN=` trong `.env`. Token cần quyền đọc dataset riêng `DS314/img314`.

### Bước 3 — Lấy ảnh và dữ liệu gán nhãn

Chọn một trong ba cách:

```powershell
.venv\Scripts\python.exe tools\huggingface_data.py download --images download
.venv\Scripts\python.exe tools\huggingface_data.py download --images skip
.venv\Scripts\python.exe tools\huggingface_data.py download --images D:\duong\den\anh
```

- `download`: tải cả 5.000 ảnh gốc về `data/dataset/images/`.
- `skip`: chỉ lấy nhãn/metadata nguồn; web sẽ thiếu ảnh.
- `<đường dẫn>`: liên kết tới thư mục ảnh có sẵn; nhớ set `FINAL_DATASET_DIR` tới thư mục đó.

Lưu ý: `tools\huggingface_data.py` **không tải** `models/`, `llama.cpp/` và cache final retrieval. Các mục đó phải copy riêng.

### Bước 4 — Đặt model, parser và cache vào đúng chỗ

Tạo thư mục nếu chưa có:

```powershell
mkdir metadata
mkdir models\Qwen-4B
mkdir models\siglip2-so400m-patch16-256
mkdir llama.cpp
mkdir data\cache\final_retrieval
```

Từ máy đang giữ bản chốt, copy các file sau sang máy mới, giữ nguyên tên:

```powershell
copy "<BAN_CHOT>\metadata\metadata.json" "metadata\metadata.json"

copy "<BAN_CHOT>\models\yolo26x.pt" "models\yolo26x.pt"
xcopy /E /I "<BAN_CHOT>\models\siglip2-so400m-patch16-256" "models\siglip2-so400m-patch16-256"
copy "<BAN_CHOT>\models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" "models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

copy "<BAN_CHOT>\llama.cpp\llama-server.exe" "llama.cpp\llama-server.exe"

copy "<BAN_CHOT>\data\cache\final_retrieval\det_boxes_crowdfix100_yolo26x.json" "data\cache\final_retrieval\det_boxes_crowdfix100_yolo26x.json"
copy "<BAN_CHOT>\data\cache\final_retrieval\person_crop_combined_yolo26x.npz" "data\cache\final_retrieval\person_crop_combined_yolo26x.npz"
copy "<BAN_CHOT>\data\cache\final_retrieval\parsed_queries_crowdfix100.jsonl" "data\cache\final_retrieval\parsed_queries_crowdfix100.jsonl"
```

Nếu model/cache nằm ở chỗ khác, không cần copy vào cây repo: khai báo đường dẫn tuyệt đối tương ứng trong `.env` (xem bước 5). Ngoại lệ: `tools\run_app.bat` hiện kiểm tra cứng các path mặc định của GGUF và 2 cache; nếu bạn đổi path, hãy chạy trực tiếp `python retrieval\web_app.py` thay vì `.bat`.

### Bước 5 — Sửa `.env`

Mở `.env` và chỉnh các dòng cần thiết. Không commit file này.

```env
FINAL_DATASET_DIR=data/dataset/images
FINAL_METADATA_PATH=metadata/metadata.json
FINAL_CACHE_DIR=data/cache/final_retrieval
FINAL_SIGLIP_PATH=models/siglip2-so400m-patch16-256
FINAL_YOLO_PATH=models/yolo26x.pt
FINAL_PARSER_MODEL=models/Qwen-4B/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf
FINAL_LLAMA_SERVER_EXE=llama.cpp/llama-server.exe

FINAL_EMBED_DEVICE=cuda
FINAL_LLAMA_HOST=127.0.0.1
FINAL_LLAMA_PORT=8081

FINAL_COUNT_TOLERANCE=1
FINAL_BM25_WEIGHT=0.10
FINAL_COUNT_BONUS=0.01
FINAL_NEIGHBOR_SPAN=0
FINAL_CROWD_ALPHA=1.0
FINAL_USE_META_BOXES=1

DRES_URL=https://dres.2hbread.com/api/v2
DRES_USERNAME=<tên đăng nhập DRES>
DRES_PASSWORD=<mật khẩu DRES>
DRES_COLLECTION=castle5000
DRES_ITEM_PREFIX=day1_Kitchen_
DRES_EVALUATION_ID=<id đợt đánh giá>
DRES_SESSION_ID=<session id>
```

Giải thích ngắn:

- `FINAL_DATASET_DIR`: có là Path tuyệt đối; engine tìm `.jpg` đệ quy (`retrieval/final_config.py:40`).
- `FINAL_COUNT_BONUS=0.01`: điểm thưởng theo `min_count`, đang bật (`retrieval/final_search.py:199`).
- `FINAL_NEIGHBOR_SPAN=0`: tắt dedupe ảnh cùng giờ; đặt `3` nếu muốn bật, nhưng benchmark giảm Recall@20.
- `FINAL_EMBED_DEVICE=cpu` nếu máy không có GPU; có thể thêm `FINAL_LLAMA_N_GPU_LAYERS=0`.
- Các biến được đọc trong `retrieval/final_config.py:40-67`; path tương đối được resolve từ gốc repo.

### Bước 6 — Metadata: copy hay sinh lại?

Chọn **một** trong hai:

```powershell
copy "<BAN_CHOT>\metadata\metadata.json" "metadata\metadata.json"
```

Hoặc, nếu chưa có bản chốt nhưng đã có `data/exports` và nhãn từ HF:

```powershell
.\tools\build_index.bat
```

`tools\build_index.bat:14` gọi `retrieval\build_metadata.py` để ghi `metadata/metadata.json`, sau đó dựng chỉ mục legacy. Nếu muốn tái lập đúng kết quả benchmark, nên copy metadata bản chốt thay vì sinh lại.

### Bước 7 — Chạy web

```powershell
.\tools\run_app.bat
```

Mở <http://127.0.0.1:8314>. Với cache đầy đủ, khởi động khoảng ~40 giây. Nếu để engine tự sinh cache, lần đầu có thể mất nhiều phút và cần GPU/YOLO/SigLIP.

Nếu `run_app.bat` chặn vì thiếu cache nhưng bạn muốn tự sinh, chạy trực tiếp:

```powershell
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe retrieval\web_app.py --no-browser
```

Engine sẽ gọi `detect_boxes` và `embed_crops` (`retrieval/final_pipeline.py:103`, `:215`) rồi ghi ngược file cache vào `FINAL_CACHE_DIR`.

## 4. Kiểm tra sau khi chạy

- Trang web hiện dòng parse: số người, từng người, cảnh, và số ảnh còn lại sau mỗi lớp.
- `/api/search` trả `ranking_profile = yolo26x_siglip2_bm25+count`.
- Với dataset 5.000 ảnh, log khởi động có dạng `layers=[5000, 2645, 2645]`.
- Benchmark nhanh:

```powershell
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe -m retrieval.benchmark120
```

Kết quả mong đợi khi dùng đúng assets bản chốt: R@1 `0.2000`, R@5 `0.4500`, R@10 `0.5333`, R@20 `0.6250`, MRR@20 `0.3156`.

Test tối thiểu:

```powershell
.venv\Scripts\python.exe -m pytest retrieval/tests -q
node --test retrieval/tests/settings.test.js
git diff --check
```

`tools\run_tests.bat` có thể fail ở `tools\huggingface_data.py:121` nếu path temp Windows chứa dấu/khoảng trắng khi chạy `mklink /J`; đó là lỗi môi trường, không phải lỗi retrieval. Chạy riêng các lệnh pytest/node ở trên để xác nhận code.

## 5. Xử lý lỗi thường gặp

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| `Chưa có metadata. Chạy tools\build_index.bat trước.` | Thiếu `metadata/metadata.json` | Copy từ bản chốt hoặc chạy `tools\build_index.bat` |
| `Chưa có cache detection YOLO26x...` / `Chưa có cache crop SigLIP2...` | Thiếu 2 file cache final | Copy vào `data/cache/final_retrieval/`, hoặc chạy thẳng `python retrieval\web_app.py` để tự sinh |
| `LLM parse failed (...); using rule parser` | Thiếu GGUF, thiếu `llama-server.exe`, hoặc port `8081` bận | Copy assets, đổi `FINAL_LLAMA_PORT`, hoặc chấp nhận fallback parser luật |
| Ảnh trắng/không `/api/image` | Sai `FINAL_DATASET_DIR` hoặc ảnh không phải `.jpg` | Trỏ tới thư mục chứa `<HH_FRAME>.jpg`, kiểm tra recursive |
| `CUDA out of memory` | GPU nhỏ | `FINAL_EMBED_DEVICE=cpu`, `FINAL_LLAMA_N_GPU_LAYERS=0` |
| Lỗi DRES/Kéo đề trống | Chưa điền DRES config | Sửa `.env` hoặc mục **Cấu hình DRES** trên web |
| Viewer Node lỗi | Chưa `npm install` | Cài Node 18+, chạy lại `tools\setup.bat` |
| `git status` hiện file lạ | File sinh chưa nằm trong ignore | Kiểm tra lại mục 1; không commit `.env`, model, cache, ảnh |

## 6. Những file tuyệt đối không commit

```text
.env
.venv/
data/
models/
llama.cpp/
metadata/
**/__pycache__/
labeling/label_viewer/node_modules/
labeling/annotations/enriched/
*.zip
```

Xem thêm kiến trúc và lựa chọn thiết kế tại `docs/retrieval-design.md` và `README.md`.
