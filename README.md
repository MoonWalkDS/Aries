# Aries – Tìm ảnh Castle5000 bằng tiếng Việt

Đồ án môn DS314, lớp DS314.R11, nhóm **Aries**.

| Thành viên | MSSV |
|---|---|
| Trần Kim Hiệu | 24520513 |
| Lê Hoài Nam | 24521104 |
| Nguyễn Bảo Long | 24521002 |
| Nguyễn Minh Quốc | 25521539 |

**Bài toán:** cho một câu mô tả tiếng Việt, tìm đúng ảnh trong 5.000 ảnh camera bếp của bộ Castle5000, rồi nộp đáp án lên
hệ thống thi DRES.

**Chức năng chính:**

- Tách đề thành số người và từng người bằng Qwen 4B; sửa được ngay trên trang.
- Xếp hạng: phát hiện người bằng YOLO26x, ghép người trong đề với người trong ảnh bằng SigLIP2, cộng điểm BM25.
- Ẩn ảnh đã xem và khôi phục lại; ảnh đã ẩn không hiện lại ở truy vấn sau của cùng đề.
- Xem từng frame trên dòng thời gian của cả giờ.
- Kéo đề và nộp bài lên DRES.

**Phiên bản:** mỗi phiên bản nằm trên một nhánh. `v1` tách đề theo luật; `v2` (bản này) dùng Qwen 4B, YOLO26x và ghép người bằng
Hungarian; `v3` dùng lại bộ xếp hạng của `v1` và thêm tách đề bằng Qwen 4B hoặc OpenAI.
Cả ba phiên bản dùng chung giao diện web.

**Thứ tự đọc:** [Cài đặt](#cài-đặt) → [Mở ứng dụng và thi](#mở-ứng-dụng-và-thi) → [Bốn lệnh chính](#bốn-lệnh-chính) (index, truy vấn, đánh giá, demo) →
[Lỗi thường gặp](#lỗi-thường-gặp).

## Yêu cầu

- Windows 10/11, Python 3.12. Node.js 18+ chỉ cần khi mở viewer nhãn hoặc chạy test giao diện.
- Khoảng 25 GB đĩa trống cho thư viện, model và dữ liệu.
- GPU NVIDIA. Số đo dưới đây chạy trên RTX 4050 Laptop 6 GB. Máy không có GPU: đặt `FINAL_EMBED_DEVICE=cpu` và
  `FINAL_LLAMA_N_GPU_LAYERS=0` trong `.env`; nhóm chưa đo trường hợp này.
- Mạng để tải model ở bước 4 của phần Cài đặt (khoảng 7 GB).
- Tài khoản Hugging Face miễn phí. Dataset [`DS314/img314`](https://huggingface.co/datasets/DS314/img314) công khai, không cần xin quyền.

Phiên bản thư viện đã chạy thử: Python 3.12.10, torch 2.11.0+cu128, open_clip_torch 4.3.0, transformers 5.27.1, numpy 2.5.5,
huggingface_hub 2.8.0, ultralytics 8.4.266, llama.cpp b13815. Danh sách đầy đủ ở `requirements.txt`.

## Cài đặt

### Chuẩn bị

1. Cài [Python 3.12](https://www.python.org/downloads/windows/) (nhớ tick **Add python.exe to PATH**) và [Git](https://git-scm.com/downloads/win).
2. Mở PowerShell: nhấn phím Windows, gõ `PowerShell`, nhấn `Enter`. Kiểm tra bằng lệnh sau, phải in ra `Python 3.12...`:

   ```powershell
   python --version
   ```

3. Tải mã nguồn của bản `v2` rồi vào thư mục vừa tải:

   ```powershell
   git clone --branch v2 https://github.com/MoonWalkDS/Aries.git
   ```

   ```powershell
   cd Aries
   ```

Mọi lệnh từ đây chạy trong cửa sổ PowerShell này, ở **thư mục gốc của repo** (thư mục `Aries` có chứa `README.md`). Mở cửa sổ mới thì
phải `cd` vào lại thư mục đó.

### Các bước cài

1. Cài môi trường. Lệnh này tạo `.venv`, cài thư viện và tạo `.env` từ `.env.example`. Lần đầu phải tải vài GB. Chờ đến khi hiện
   `[XONG]` rồi nhấn phím bất kỳ:

   ```powershell
   .\tools\setup.bat
   ```

2. Đăng nhập Hugging Face. **Không cần cài riêng Hugging Face CLI:** bước 1 đã cài lệnh `hf` vào `.venv`. Gọi đúng đường dẫn
   `.venv\Scripts\hf.exe` như dưới đây; gõ `hf` không thì PowerShell có thể báo không tìm thấy lệnh.

   - Tạo tài khoản ở [huggingface.co](https://huggingface.co/join) nếu chưa có.
   - Vào [Settings → Access Tokens](https://huggingface.co/settings/tokens), tạo token loại **Read** rồi sao chép.
   - Chạy lệnh sau và làm theo hướng dẫn. Khi được hỏi token thì dán vào rồi nhấn `Enter`; token có thể không hiện ra khi dán.

   ```powershell
   .venv\Scripts\hf.exe auth login
   ```

   Kiểm tra lại, lệnh phải in ra tên tài khoản:

   ```powershell
   .venv\Scripts\hf.exe auth whoami
   ```

   Nếu báo không tìm thấy `hf.exe` thì bước 1 chưa cài xong. Cài lại riêng phần này:

   ```powershell
   .venv\Scripts\python.exe -m pip install -U huggingface_hub
   ```

3. Tải dữ liệu và ảnh gốc (riêng ảnh khoảng 1,2 GB):

   ```powershell
   .\tools\download_data.bat --images download
   ```

   Mất khoảng 40–60 phút trên máy đo, tùy mạng. Thanh tiến trình có thể đứng yên nhiều phút dù vẫn đang tải; chờ đến khi hiện `[XONG]`.

   Đã có sẵn ảnh trên máy thì thay `download` bằng đường dẫn thư mục ảnh.

4. Tải model và llama.cpp. Tên file và thư mục phải đúng như dưới đây vì `.env` trỏ tới đó:

   ```powershell
   .venv\Scripts\hf.exe download Ultralytics/YOLO26 yolo26x.pt --local-dir models
   ```

   ```powershell
   .venv\Scripts\hf.exe download google/siglip2-so400m-patch16-256 --local-dir models\siglip2-so400m-patch16-256
   ```

   ```powershell
   .venv\Scripts\hf.exe download bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf --local-dir models\Qwen-4B
   ```

   ```powershell
   Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b13815/llama-b13815-bin-win-vulkan-x64.zip -OutFile llama.zip
   ```

   ```powershell
   Expand-Archive llama.zip -DestinationPath llama.cpp
   ```

   Thiếu Qwen hoặc llama.cpp thì chương trình vẫn chạy nhưng tự chuyển sang tách đề theo luật, kết quả kém hơn.

Sau các bước trên, repo phải có:

```
data/
  dataset/images/                    5.000 ảnh, ví dụ 08_1002.jpg
  dataset/raw/teacher_metadata.csv   mô tả ảnh của thầy
  exports/castle_dataset.jsonl       nhãn người, vùng, vật thể của từng ảnh
  exports/caption/captions.jsonl     caption tiếng Việt
  exports/embeddings/                vector ảnh và vector người
  exports/search_index/              chỉ mục dựng sẵn (dùng cho engine cũ)
models/
  yolo26x.pt
  siglip2-so400m-patch16-256/
  Qwen-4B/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf
llama.cpp/llama-server.exe
```

## Mở ứng dụng và thi

Làm phần này sau khi [cài đặt](#cài-đặt) xong. Giao diện của cả ba phiên bản giống nhau.

### Bước 1. Mở ứng dụng

Mở Qwen trước trong một cửa sổ PowerShell riêng ở thư mục gốc của repo và **để nguyên cửa sổ đó**. Không mở trước thì tìm chậm hơn:

```powershell
.\llama.cpp\llama-server.exe -m models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf --host 127.0.0.1 --port 8081 -c 2048 -ngl 99 --jinja
```

Sau đó mở app ở cửa sổ còn lại:

```powershell
.\tools\run_app.bat
```

Lần mở đầu tiên phải quét cả 5.000 ảnh (khoảng 13 phút trên máy đo), nên **mở thử trước ngày thi**.

Chờ khoảng 1–2 phút đến khi cửa sổ PowerShell in `Sẵn sàng: http://127.0.0.1:8314`. Trình duyệt tự mở trang tìm ảnh; nếu không, tự mở
địa chỉ đó. **Giữ cửa sổ PowerShell mở** trong lúc dùng. Tắt ứng dụng bằng `Ctrl+C`.

### Bước 2. Tìm thử, không cần tài khoản

1. Hộp **Cấu hình DRES** tự hiện khi chưa có tài khoản. Bấm **Đóng**.
2. Gõ `Một người đang mở tủ lạnh trong bếp.` vào ô đề, bấm **Tìm** hoặc nhấn `Ctrl+Enter`.
3. Ảnh hiện theo thứ tự từ khớp nhất. Bấm vào ảnh để xem lớn, `Esc` để đóng, `←` `→` để chuyển trang.

### Bước 3. Chuẩn bị trước giờ thi

1. Bấm biểu tượng phích cắm ở góc trên bên phải để mở **Cấu hình DRES**. Điền `DRES_USERNAME` và `DRES_PASSWORD` do ban tổ chức cấp, giữ
   nguyên các ô còn lại trừ khi ban tổ chức báo khác, rồi bấm **Lưu**. Thông tin lưu vào `.env` trên máy này.
2. Bấm biểu tượng bánh răng, chọn **Dùng cấu hình thi**: 6 ảnh mỗi trang, tự kiểm tra gợi ý mới mỗi 10 giây có âm báo, luôn hỏi trước khi
   nộp, và ẩn phần tách đề (nhấn `F` để hiện lại).
3. Bấm **Truy vấn lại** để thử kết nối. Trang báo `Không có task chạy` hoặc `Chưa có đề` là đã kết nối được, chỉ là chưa đến giờ thi. Nếu báo lỗi, xem bảng ở cuối mục này.

### Bước 4. Làm một câu

1. **Lấy đề.** Khi ban tổ chức bắt đầu câu, bấm **Truy vấn lại**. Trang tự điền đề, tìm luôn và hiện đồng hồ đếm ngược ở góc trên bên trái.
2. **Xem kết quả.** Nhấn `1`–`9` để mở ảnh thứ mấy của trang. Ảnh không phải thì trỏ chuột vào rồi nhấn `Delete` để ẩn; `Z` để hoàn tác.
   Ảnh đã ẩn không hiện lại trong cả câu đó; xem hoặc khôi phục ở **Kho ảnh loại**.
3. **Gần đúng nhưng lệch thời điểm.** Mở ảnh lớn, nhấn `,` hoặc `.` để lùi hoặc tới từng ảnh trong cùng giờ, hay kéo trên dòng thời gian.
   `/` để về ảnh ban đầu.
4. **Chưa thấy ảnh đúng.** Nhấn `F` để hiện phần tách đề, sửa số người, giờ hoặc mô tả từng người rồi bấm **Tìm lại**.
5. **Có gợi ý mới.** Trang hiện thanh báo ở đầu trang. Nhấn `N` để lấy gợi ý mới và tìm lại. Các nút `L1`, `L2`... để quay về gợi ý trước.
6. **Nộp.** Mở đúng ảnh rồi nhấn `Enter`, hoặc bấm **Nộp** trên ảnh. Kiểm tra ảnh trong hộp xác nhận rồi nhấn `Enter` lần nữa.
   **Nộp sai bị trừ điểm.**
7. **Đọc kết quả** ở góc dưới bên trái:
   - `ĐÚNG`: xong câu này, chờ câu sau.
   - `SAI`: tìm tiếp rồi nộp ảnh khác.
   - `ĐANG CHỜ CHẤM`: không cần làm gì.

Sang câu mới, trang cũng báo như có gợi ý mới: nhấn `N` rồi làm lại từ bước 4.2.

**Câu hỏi QA (trả lời bằng chữ):** khi kéo đề, trang tự chuyển sang **Nộp QA** nếu DRES báo loại câu hỏi này; nếu chưa chuyển thì nhấn `Q`.
Gõ câu trả lời vào ô **Câu trả lời QA**, nhấn `Enter` rồi xác nhận.

### Khi thi gặp lỗi

| Trang báo | Cách xử lý |
|---|---|
| `Thiếu DRES_USERNAME / DRES_PASSWORD` hoặc lỗi `401` | Mở **Cấu hình DRES**, điền lại tài khoản và mật khẩu rồi bấm **Lưu** |
| `Chưa có buổi thi nào đang ACTIVE` | Ban tổ chức chưa mở buổi thi. Chờ rồi bấm **Truy vấn lại** |
| `404` | Xoá trống `DRES_EVALUATION_ID` để trang tự lấy, rồi bấm **Lưu** |
| `400` khi nộp | Câu đã hết giờ hoặc chưa bắt đầu |
| `412` khi nộp | Ảnh này đã nộp rồi, hoặc nhóm đã nộp đúng câu này |
| Không gọi được trang | Cửa sổ PowerShell đã bị tắt. Làm lại bước 1 |

Nhấn `?` trên trang để xem đủ phím tắt. Phím tắt không chạy khi con trỏ đang ở trong ô nhập: bấm vào dòng số trang
(ví dụ `1–6 / 300`) để thoát khỏi ô nhập, tránh bấm nhầm vào ảnh.

## Bốn lệnh chính

### 1. Tạo index

```powershell
.venv\Scripts\python.exe retrieval\build_metadata.py
```

- **Đầu vào:** `castle_dataset.jsonl`, `captions.jsonl`, `teacher_metadata.csv`.
- **Đầu ra:** `metadata/metadata.json`. Dòng cuối bắt đầu bằng `5000 ảnh -> ...\metadata\metadata.json`.

Chỉ mục người (khung YOLO26x và vector SigLIP2) được tạo ở **lần truy vấn đầu tiên** và lưu vào `data/cache/final_retrieval/`. Lần đó
phải quét cả 5.000 ảnh, mất khoảng 13 phút trên máy đo; các lần sau dùng lại cache.

### 2. Truy vấn

```powershell
.venv\Scripts\python.exe retrieval\query.py "Một người đang mở tủ lạnh trong bếp." --top 5 --out data\runtime\query.json
```

- **Đầu vào:** một câu tiếng Việt. Chương trình tự mở Qwen 4B để tách đề rồi tự tắt.
- **Đầu ra:** in hạng, ID ảnh và điểm; `--out` ghi kết quả đầy đủ ra JSON.
- **Kết quả mẫu:**

  ```
    1  15_2393  0.231
    2  11_2046  0.226
    3  19_100  0.217
    4  12_981  0.211
    5  12_2254  0.210
  ```

- Thấy dòng `LLM parse failed (...); using rule parser` nghĩa là Qwen chưa chạy được và đề được tách theo luật.

### 3. Đánh giá

Mở một cửa sổ PowerShell khác ở gốc repo và để Qwen chạy sẵn, nếu không mỗi câu sẽ phải nạp lại model:

```powershell
.\llama.cpp\llama-server.exe -m models\Qwen-4B\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf --host 127.0.0.1 --port 8081 -c 2048 -ngl 99 --jinja
```

GPU 6 GB không đủ chỗ cho cả Qwen và SigLIP2 thì đổi `-ngl 99` thành `-ngl 0` để Qwen chạy bằng CPU. Thử 4 câu trên máy đo: tốc độ
tương đương, bớt khoảng 1,6 GB bộ nhớ GPU. Sau đó chạy:

```powershell
.venv\Scripts\python.exe retrieval\benchmark120.py --queries retrieval\benchmark120.jsonl
```

- **Đầu vào:** 120 truy vấn kèm đáp án trong `retrieval/benchmark120.jsonl`.
- **Đầu ra:** in một dòng JSON và ghi thêm vào `data/runtime/benchmark120_results.jsonl`.
- **Kết quả đã đo:**

  | Tách đề | R@1 | R@5 | R@10 | R@20 | MRR@20 |
  |---|---:|---:|---:|---:|---:|
  | Qwen 4B | .2000 | .4333 | .5000 | .6083 (73/120) | .3102 |
  | Theo luật (không có Qwen) | .1417 | .4000 | .4750 | .5833 (70/120) | .2598 |

Kết quả được chấm theo đúng ID ảnh, mỗi câu một đáp án. Trên máy đo, lần đầu mất khoảng 25 phút (trung vị khoảng 12 giây mỗi câu), phần lớn
là thời gian Qwen tách đề. Qwen đã tách câu nào thì lưu cache câu đó, nên lần chạy sau chỉ khoảng 1 phút.

Kết quả từng câu của `v1`, `v2` và `v3` nằm trong [`ket-qua-3-phien-ban/`](ket-qua-3-phien-ban/). Ở đó `v3` tách đề bằng GPT-6 nên
điểm khác với `v3` tách đề theo luật (Hit@20 .5917 so với .6333; MRR@20 .3424 so với .3268).

### 4. Demo

```powershell
.venv\Scripts\python.exe retrieval\web_app.py
```

- **Mong đợi:** in `Sẵn sàng: http://127.0.0.1:8314` và tự mở trình duyệt. Nhấn `Ctrl+C` để tắt.
- **Đầu ra:** nhật ký tìm và nộp ở `data/runtime/search_logs/searches.jsonl`.
- Không có tài khoản DRES vẫn tìm ảnh được: đóng hộp **Cấu hình DRES**, gõ đề rồi bấm **Tìm**.
- Để tìm nhanh, mở sẵn Qwen như ở mục Đánh giá.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không chạy hoặc mở Microsoft Store | Cài lại Python 3.12, tick **Add python.exe to PATH**, rồi mở cửa sổ PowerShell mới |
| Không tìm thấy `.venv\Scripts\python.exe` hoặc `.\tools\setup.bat` | Đang đứng sai thư mục: `cd` vào thư mục `Aries`. Đúng thư mục mà vẫn lỗi thì chạy lại `setup.bat` |
| `Chưa đăng nhập Hugging Face` | Làm lại bước 2 của phần Cài đặt |
| Tải dữ liệu bị ngắt hoặc báo `429` | Chạy lại đúng lệnh đó, file đã tải được giữ |
| `CUDA out of memory` | Đóng chương trình khác đang dùng GPU rồi chạy lại |
| Hiện `Model config: bos_token_id must be...` | Chỉ là cảnh báo, bỏ qua |
| `LLM parse failed (...)` | Kiểm tra model Qwen và `llama.cpp\` ở bước 4 của phần Cài đặt |

## Cấu trúc

```
ket-qua-3-phien-ban/     kết quả chạy 120 câu của v1, v2, v3 (v3 tách đề bằng GPT-6), kèm log từng câu
notebooks/               mã nguồn 11 notebook đã chạy trên Kaggle, xem notebooks/README.md
labeling/                HỆ THỐNG GÁN NHÃN: sinh dữ liệu cho truy vấn
  config.yaml              đường dẫn, ngưỡng, model (đường dẫn tính từ labeling/; dữ liệu ở ../data)
  pipeline/                main.py (stage adl, enrich, pipeline, bundle), modules/, notebooks/ cho Kaggle/Colab
  caption/                 caption tiếng Việt: export.py dựng đầu vào, codex.py gọi Codex CLI theo lô (batch.py)
  label_viewer/            web duyệt và sửa nhãn (Node)
  label_definitions/       định nghĩa các lớp nhãn: hành động, vùng cố định (.yaml)
  annotations/             nhãn người duyệt (trong git, không tái tạo được) + file máy sinh (tải từ HF)
  requirements-cloud.txt   thư viện cho Kaggle/Colab
retrieval/               HỆ THỐNG TRUY VẤN
  query_parser.py          tách đề tiếng Việt: số người, tên, cụm-người, cụm-nhóm, cảnh
  text_match.py            bỏ dấu, tách từ, BM25, ghép một-một cụm-người với người
  final_search.py          engine của v2: lọc số người, ghép người, xếp hạng
  final_pipeline.py        YOLO26x, crop người, SigLIP2, Hungarian
  llm_query_parser.py      tách đề bằng Qwen 4B qua llama-server, có cache
  bm25_full.py             BM25 trên mô tả người, vật thể, caption
  final_config.py          đường dẫn và tham số, đọc từ .env (FINAL_*)
  build_metadata.py        dựng metadata/metadata.json
  search_engine.py         engine 3 lớp cũ của v1; SearchEngine() mặc định trả engine của v2
  build_search_index.py    dựng chỉ mục cho engine cũ
  web_app.py, index.html   web truy vấn + nộp DRES
  query.py                 truy vấn một câu từ dòng lệnh
  benchmark120.py          đánh giá 120 câu trong benchmark120.jsonl
  evaluate.py              thử nhanh trên dev_queries.json
  search_log.py            nhật ký mọi lần tìm/nộp: data/runtime/search_logs/searches.jsonl
  rank_report.py           sau buổi thi: dò hạng ảnh đúng trong nhật ký, xuất CSV + bảng Recall@K
  common.py                hằng số, đường dẫn, hàm dùng chung
submission/              HỆ THỐNG NỘP BÀI: fetch_task.py (kéo đề), submit_task.py (đăng nhập, nộp bài DRES)
tools/                   các file .bat + huggingface_data.py (tải / đẩy dữ liệu HF)
data/                    (không vào git) dataset/ ảnh + mô tả của thầy, intermediate/ đầu ra trung gian, exports/ sản phẩm
docs/                    thiết kế
requirements.txt         thư viện máy local (setup.bat cài)
```

## Các file `.bat` (trong `tools/`)

| File | Việc |
|---|---|
| `setup.bat` | Tạo `.venv`, cài thư viện (torch CUDA nếu có GPU NVIDIA), cài viewer, tạo `.env` từ `.env.example` |
| `download_data.bat` | Tải `data/` từ HF. Không tham số thì hỏi; hoặc `--images download`, `--images skip`, `--images D:\anh` |
| `run_app.bat` | Web truy vấn + nộp DRES. Cần có `metadata/metadata.json` và Qwen 4B. Lần đầu tự quét ảnh để tạo chỉ mục người. `--no-browser` để không mở trình duyệt |
| `run_viewer.bat` | Viewer duyệt và sửa nhãn ở http://127.0.0.1:5173 (xem `labeling/label_viewer/README.md`) |
| `build_index.bat` | Dựng lại `metadata.json` và chỉ mục của engine cũ sau khi caption hoặc nhãn đổi |
| `run_tests.bat` | Chạy toàn bộ test (pytest + viewer) |
| `upload_data.bat` | Chủ dữ liệu: đẩy `data/` lên HF. Hỏi xác nhận trước khi đẩy |

Bấm đúp để mở được. Mỗi file in việc đang làm và giữ cửa sổ mở khi kết thúc: `[XONG]` là chạy xong, `[CHƯA XONG]` là dừng vì lỗi
hoặc bị huỷ, lý do nằm ngay phía trên. Nhấn phím bất kỳ để đóng.

Mỗi file tự chuyển về gốc repo rồi gọi một lệnh Python/Node, nên cũng chạy tay được, ví dụ
`.venv\Scripts\python.exe retrieval\web_app.py`.

## Cách xử lý truy vấn

Code: `retrieval/final_search.py` và `retrieval/final_pipeline.py`. Tham số nằm trong `.env` (`FINAL_*`).

1. **Tách đề** bằng Qwen 4B thành danh sách mô tả từng người và khoảng số người. Kết quả được lưu cache. Qwen lỗi thì dùng luật.
2. **Lọc số người:** giữ ảnh có số người trong khoảng của đề, cho lệch 1 người. Form trên web lọc thêm được theo giờ và tên bắt buộc.
3. **Ghép người:** so từng mô tả với từng người do YOLO26x và nhãn tìm được bằng SigLIP2, rồi ghép một-một bằng thuật toán
   Hungarian. Ảnh đông người bị trừ điểm để không được lợi vì có nhiều lựa chọn.
4. **Điểm cuối** = điểm ghép người + 0,10 × BM25 + thưởng nhỏ khi số người gần với đề.

Trong form tách đề, **Giới tính** và **+ cảnh** chưa ảnh hưởng tới kết quả của `v2`.

`retrieval\evaluate.py` thử nhanh cách BTC thêm dần gợi ý trên 7 đề trong `retrieval/dev_queries.json`.

Nhật ký buổi thi: `web_app.py` ghi mỗi lần tìm (câu truy vấn, bản sửa tay, danh sách id kết quả) và mỗi lần nộp
vào `data/runtime/search_logs/searches.jsonl`, kèm task DRES đang chạy và tên hệ thống (branch + commit; đặt
`SEARCH_SYSTEM=...` để đổi tên). Sau buổi thi, khi có đáp án (CSV `task,image_ids` theo taskId hoặc taskTemplateId,
hoặc JSON `{task: [id, ...]}`):

    .venv\Scripts\python.exe retrieval\rank_report.py --truth dap_an.csv

In bảng Recall@K (số chính: cửa sổ ±3 khung cùng giờ) và ghi `searches.csv`, `tasks.csv`, `summary.md` vào
`data/runtime/search_logs/report/`.

## Chạy lại pipeline gán nhãn từ ảnh gốc

Chỉ cần khi có ảnh mới hoặc muốn làm lại nhãn. Các bước GPU nặng chạy trên Kaggle/Colab; máy 6 GB không đủ cho VLM.
Mọi lệnh chạy ở gốc repo bằng `.venv\Scripts\python.exe`.

| Bước | Lệnh | Nơi chạy |
|---|---|---|
| 1. Đóng gói mã nguồn | `labeling\pipeline\main.py bundle code` → `data/castle_code.zip` | local |
| 2. Embedding, crop người/vùng, vòng gợi ý, gộp | notebook `labeling/pipeline/notebooks/castle_enrich_cloud.ipynb` (chạy `pipeline`, rồi `bundle pack`) | Kaggle/Colab |
| 3. Nhận kết quả | `labeling\pipeline\main.py bundle unpack <castle_results.zip>` | local |
| 4. VLM duyệt nhãn vòng đầu | notebook `labeling/pipeline/notebooks/castle_vlm_review.ipynb`, rồi `bundle unpack <castle_results_vlm.zip>` | Kaggle/Colab |
| 5. Vật thể, danh tính, gộp hành động | `labeling\pipeline\main.py enrich objects`, `enrich identities`, `enrich actions` | local (GPU nhỏ được) |
| 6. Người duyệt sửa nhãn | `tools\run_viewer.bat` | local |
| 7. Gộp thành dataset | `labeling\pipeline\main.py enrich merge` → `labeling/annotations/enriched/`, `data/exports/castle_dataset.jsonl` | local |
| 8. Caption | `labeling\caption\export.py`, rồi `labeling\caption\codex.py --model default --limit 25` thử, sau đó bỏ `--limit` | local (cần Codex CLI đã đăng nhập) |
| 9. Chỉ mục truy vấn | `tools\build_index.bat` | local |
| 10. Chia sẻ dữ liệu | `tools\upload_data.bat` | local |

Chi tiết từng stage: `python labeling\pipeline\main.py --help` và docstring đầu mỗi module trong `labeling/pipeline/modules/`.

## Ghi chú

- Nhãn người duyệt trong `labeling/annotations/` (`approved.json`, `rejected.json`, `identity_names.json`,
  `custom_labels.json`, `manual_boxes.json`, `outfits.yaml`) là công sức không tái tạo được: commit sau mỗi đợt duyệt.
  `tools\download_data.bat` không bao giờ ghi đè các file này.
- Tên danh tính là nhãn riêng biệt: hai tên gần giống nhau là hai người khác nhau.
- `.env` chứa mật khẩu DRES và token: không commit.
