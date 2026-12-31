<h1 align="center">Aries</h1>

<div align="center">

**Tìm ảnh bếp bằng tiếng Việt**

Đồ án môn DS314 · Lớp DS314.R11 · Nhóm Aries

[v1](https://github.com/MoonWalkDS/Aries/tree/v1) · [v2](https://github.com/MoonWalkDS/Aries/tree/v2) · **v3**

| Thành viên | MSSV |
|---|---|
| Trần Kim Hiệu | 24520513 |
| Lê Hoài Nam | 24521104 |
| Nguyễn Bảo Long | 24521002 |
| Nguyễn Minh Quốc | 25521539 |

</div>

> Nhánh `main` có cùng mã nguồn với [`v3`](https://github.com/MoonWalkDS/Aries/tree/v3), bản mới nhất. Mỗi nhánh có README riêng mô tả kiến trúc và cách chạy của bản đó.

**Bài toán:** cho một câu mô tả tiếng Việt, tìm đúng ảnh trong 5.000 ảnh camera bếp của bộ Castle5000, rồi nộp đáp án lên hệ thống thi DRES.

## Mục lục

- **Tìm hiểu:** [Phiên bản này](#phiên-bản-này) · [Kiến trúc](#kiến-trúc) · [Ví dụ đầu vào/đầu ra](#ví-dụ-đầu-vàođầu-ra)
- **Chạy thử:** [Yêu cầu](#yêu-cầu) · [Cài đặt](#cài-đặt) · [Mở ứng dụng và thi](#mở-ứng-dụng-và-thi) · [Lỗi thường gặp](#lỗi-thường-gặp)
- **Bốn lệnh chính:** [Tạo index](#1-tạo-index) · [Truy vấn](#2-truy-vấn) · [Đánh giá](#3-đánh-giá) · [Demo](#4-demo)
- **Tra cứu:** [Chọn cách tách đề](#chọn-cách-tách-đề) · [Cấu trúc](#cấu-trúc) · [Các file .bat](#các-file-bat) · [Nhật ký buổi thi](#nhật-ký-buổi-thi) · [Pipeline gán nhãn](#chạy-lại-pipeline-gán-nhãn-từ-ảnh-gốc)

## Phiên bản này

`v3` giữ bộ xếp hạng ba lớp của `v1` và thay phần tách đề: mô hình ngôn ngữ đọc đề, còn luật dùng để kiểm tra và dự phòng.

- **Bốn cách tách đề:** theo luật, Qwen 4B trên máy, OpenAI, OpenAI kèm viết lại theo metadata (thử nghiệm). Xem [Chọn cách tách đề](#chọn-cách-tách-đề).
- **Mô hình chỉ trả về số thứ tự đoạn văn,** không viết lại đề. Nội dung đưa vào xếp hạng vẫn là chữ gốc của đề.
- **Có kiểm tra:** phần nào sai định dạng hoặc trái với số người nêu trong đề thì dùng lại kết quả của luật.
- **Hạn chế:** Qwen cần thêm khoảng 2,5 GB model; OpenAI cần API key và có tính phí. Chọn tách theo luật thì điểm giống hệt `v1`.

Cả ba bản dùng chung một giao diện web: sửa phần tách đề tại chỗ, ẩn và khôi phục ảnh đã xem, xem từng ảnh theo dòng thời gian của cả giờ,
kéo đề và nộp bài lên DRES.

### So với các bản khác

<div align="center">

| | v1 | v2 | v3 |
|---|---|---|---|
| Tách đề | Luật | Qwen 4B | Luật, Qwen 4B hoặc OpenAI |
| Tìm người trong ảnh | Nhãn có sẵn | YOLO26x và nhãn có sẵn | Nhãn có sẵn |
| Xếp hạng | Ba lớp | Hungarian + BM25 | Ba lớp, như `v1` |
| GPU | Không bắt buộc | Cần | Không bắt buộc |

</div>

Kết quả trên 120 câu, mỗi câu có đúng một ảnh đúng:

<div align="center">

| Bản | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|
| v1, và v3 tách theo luật | .2417 | .4083 | **.5167** | **.6333** (76/120) | .3268 |
| v2 | .2000 | .4333 | .5000 | .6083 (73/120) | .3102 |
| v3 tách bằng GPT-6 | **.2667** | **.4417** | .5083 | .5917 (71/120) | **.3424** |

</div>

Với 120 câu, các mức chênh này chỉ ứng với vài câu nên chưa đủ để kết luận bản nào tốt hơn hẳn. GPT-6 được dùng qua giao diện ChatGPT,
không phải chế độ OpenAI có sẵn trong app.

## Kiến trúc

<p align="center">
  <img src="docs/figures/arch-v3.png" alt="Sơ đồ kiến trúc v3: Mô hình ngôn ngữ tách đề, luật kiểm tra lại, sau đó dùng ba lớp của v1. Nét đứt là phần chỉ có ở chế độ OpenAI + metadata." width="820">
</p>

<p align="center"><em>Mô hình ngôn ngữ tách đề, luật kiểm tra lại, sau đó dùng ba lớp của v1. Nét đứt là phần chỉ có ở chế độ OpenAI + metadata.<br>Ô xám là mô hình học máy. Phần trên (Online) chạy khi có truy vấn, phần dưới (Offline) chuẩn bị một lần.</em></p>

**Tách đề** (`ai_query_adapter.py`, `ai_parser/`):

<div align="center">

| Cách tách | Nơi chạy | Khi gặp lỗi |
|---|---|---|
| Theo luật (`rule`) | Trên máy, không cần model | Không áp dụng |
| Qwen 4B (`slm`) | Trên máy, qua llama.cpp | Tự dùng kết quả của luật, có báo trên trang |
| OpenAI (`openai`) | Gửi các đoạn của đề tới OpenAI | Lỗi API: báo trên trang. Kết quả sai định dạng: dùng luật |
| OpenAI + metadata | Như trên | Lỗi API: báo trên trang. Kết quả sai định dạng: dùng luật |

</div>

- Đề nêu rõ tổng số người thì số đó được giữ, mô hình không đổi được.
- Chế độ **OpenAI + metadata** thêm ba thứ: cụm từ tìm kiếm viết theo nhãn ảnh, gợi ý nhãn cho từng người, và lọc bỏ ảnh không có người
  mặc áo đúng màu.

**Xếp hạng** (`search_engine.py`, dùng lại ba lớp của `v1`):

<div align="center">

| Lớp | Thành phần | Trọng số |
|---|---|---:|
| 1 | Số người: đề nêu rõ / đề chỉ nêu tối thiểu | 3,0 / 0,5 |
| 1 | Tên người trong nhãn | 1,125 |
| 1 | BM25 tiếng Việt, BM25 tiếng Anh, câu cảnh SigLIP2 (lấy trung bình ba kênh) | 0,5 mỗi kênh |
| 1 | Ảnh toàn khung và vùng có người, SigLIP2 | 2,0 |
| 2 | Ghép người: hồ sơ người, từ khóa, ảnh cắt từng người, giới tính, hành động, tên | 4,5 |
| 3 | Phần cảnh của đề so với caption và mô tả của thầy | 0,75 |

</div>

- **Lớp 2** tìm cách ghép có tổng điểm cao nhất. Trong điểm ghép, ảnh cắt từng người nhân 3,0, sai giới tính trừ 2, khớp từ khóa hành động
  cộng 1, đúng tên cộng 10. Người trong đề không ghép được ai nhận -1,5, nên detector bỏ sót một người không làm mất ảnh.
- **Thứ tự cuối:** ảnh qua lớp 3 đứng trước, rồi tới ảnh dừng ở lớp 2, cuối cùng là các ảnh còn lại.

## Ví dụ đầu vào/đầu ra

**Đầu vào:** một câu mô tả ảnh bằng tiếng Việt.

```
Một người đang mở tủ lạnh trong bếp.
```

**Đầu ra:** danh sách ảnh xếp từ khớp nhất. Trên web, mỗi ảnh có hạng, ID và nút **Nộp**:

<p align="center">
  <img src="docs/figures/ui-example.jpg" alt="Giao diện web: ô nhập câu truy vấn ở trên, phần tách đề ở giữa, hai ảnh khớp nhất là 12_823 và 16_2017 ở dưới." width="820">
</p>

Cùng câu đó chạy bằng [lệnh truy vấn](#2-truy-vấn) thì in hạng, ID ảnh và điểm:

```
  1  12_823  22.418
  2  16_2017  21.641
  3  12_831  21.514
  4  16_2019  20.941
  5  16_2018  20.854
```

Đầu vào và đầu ra của từng lệnh nằm ở mục [Bốn lệnh chính](#bốn-lệnh-chính). Ví dụ này tách đề theo luật.

## Yêu cầu

- Windows 10/11, Python 3.12. Node.js 18+ chỉ cần khi mở viewer nhãn hoặc chạy test giao diện.
- Khoảng 20 GB đĩa trống cho thư viện, model và dữ liệu.
- GPU NVIDIA không bắt buộc. Số đo dưới đây chạy trên RTX 4050 Laptop 6 GB. Chạy thử bằng torch bản CPU trên cùng máy, tách đề theo luật: mở web khoảng 47 giây, mỗi lần tìm khoảng 2 giây.
- Mạng ở lần chạy đầu để tải SigLIP2 (khoảng 4,5 GB) và model dịch `opus-mt-vi-en`.
- Tài khoản Hugging Face miễn phí. Dataset [`DS314/img314`](https://huggingface.co/datasets/DS314/img314) công khai, không cần xin quyền.

Phiên bản thư viện đã chạy thử: Python 3.12.10, torch 2.11.0+cu128, open_clip_torch 4.3.0, transformers 5.27.1, numpy 2.5.5,
huggingface_hub 2.8.0, sentencepiece 0.2.3. Danh sách đầy đủ ở `requirements.txt`.

## Cài đặt

### Chuẩn bị

1. Cài [Python 3.12](https://www.python.org/downloads/windows/) (nhớ tick **Add python.exe to PATH**) và [Git](https://git-scm.com/downloads/win).
2. Mở PowerShell: nhấn phím Windows, gõ `PowerShell`, nhấn `Enter`. Kiểm tra bằng lệnh sau, phải in ra `Python 3.12...`:

   ```powershell
   python --version
   ```

3. Tải mã nguồn của bản `v3` rồi vào thư mục vừa tải:

   ```powershell
   git clone --branch v3 https://github.com/MoonWalkDS/Aries.git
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

Sau bước 3, thư mục `data/` phải có:

```
data/
  dataset/images/                    5.000 ảnh, ví dụ 08_1002.jpg
  dataset/raw/teacher_metadata.csv   mô tả ảnh của thầy
  exports/castle_dataset.jsonl       nhãn người, vùng, vật thể của từng ảnh
  exports/caption/captions.jsonl     caption tiếng Việt
  exports/embeddings/                vector ảnh và vector người
  exports/search_index/              chỉ mục dựng sẵn
```

## Mở ứng dụng và thi

Làm phần này sau khi [cài đặt](#cài-đặt) xong. Giao diện của cả ba phiên bản giống nhau.

### Bước 1. Mở ứng dụng

Cách nhanh nhất, không cần Qwen hay API key:

```powershell
$env:ARIES_QUERY_PARSER = "rule"; .venv\Scripts\python.exe retrieval\web_app.py
```

Muốn tách đề bằng Qwen 4B hoặc OpenAI thì chuẩn bị như mục [Chọn cách tách đề](#chọn-cách-tách-đề), rồi chạy lệnh sau và nhấn `1`, `2` hoặc `3` (nhấn `4` là tách theo luật, như lệnh trên):

```powershell
.\tools\run_app.bat
```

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

Cả bốn lệnh dưới đây dùng cách tách đề theo luật (`rule`), nên không cần Qwen hay API key. Mỗi lệnh mất khoảng 1–2 phút để nạp model.

### 1. Tạo index

```powershell
.venv\Scripts\python.exe retrieval\build_search_index.py
```

- **Đầu vào:** `castle_dataset.jsonl`, `captions.jsonl`, `teacher_metadata.csv`.
- **Đầu ra:** `data/exports/search_index/`. Lệnh **ghi đè** chỉ mục đang có.
- **Mong đợi:** chạy khoảng 6 phút trên máy đo, dòng cuối là `Xong: 14164 người, 68308 câu cảnh -> ...\search_index`.
- Bước tải dữ liệu đã kèm chỉ mục dựng sẵn, nên chỉ cần chạy lại khi nhãn hoặc caption thay đổi.

### 2. Truy vấn

```powershell
.venv\Scripts\python.exe retrieval\query.py "Một người đang mở tủ lạnh trong bếp." --top 5 --out data\runtime\query.json
```

- **Đầu vào:** một câu tiếng Việt.
- **Đầu ra:** in hạng, ID ảnh và điểm; `--out` ghi kết quả đầy đủ ra JSON.
- **Kết quả mẫu:**

  ```
    1  12_823  22.418
    2  16_2017  21.641
    3  12_831  21.514
    4  16_2019  20.941
    5  16_2018  20.854
  ```

### 3. Đánh giá

```powershell
.venv\Scripts\python.exe experiments\benchmark120.py --run-id chay-lai
```

- **Đầu vào:** 120 truy vấn kèm đáp án trong `experiments/benchmark120.jsonl`.
- **Đầu ra:** `experiments/logs/<run-id>/` gồm `config.json` (lệnh, commit, máy chạy), `queries.jsonl` (top 20, hạng đúng, thời gian, lỗi
  của từng câu) và `summary.json`. Lệnh dừng nếu `run-id` đã có, để không ghi đè log cũ: chạy lần nữa thì đổi tên, ví dụ `--run-id chay-lai-2`.
- **Mong đợi:** chạy khoảng 4 phút trên máy đo, ra kết quả sau:

  | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR@20 | Trung vị mỗi câu |
  |---:|---:|---:|---:|---:|---:|
  | .2417 | .4083 | .5167 | .6333 (76/120) | .3268 | khoảng 1 giây |

Kết quả được chấm theo đúng ID ảnh. Mỗi câu chỉ có một đáp án nên Hit@K bằng Recall@K. Thời gian gồm tách đề và xếp hạng, không gồm
nạp model. Thêm `--parser slm` hoặc `--parser openai` để đo với Qwen 4B hoặc OpenAI, sau khi chuẩn bị như mục
[Chọn cách tách đề](#chọn-cách-tách-đề). OpenAI có tính phí.

Log các lần đo của ba bản và bảng so sánh đầy đủ: [experiments/](experiments/README.md). `retrieval\evaluate.py` thử nhanh cách BTC thêm dần gợi ý trên 7 đề trong
`retrieval/dev_queries.json`. Lệnh này cần Qwen 4B.

### 4. Demo

```powershell
$env:ARIES_QUERY_PARSER = "rule"; .venv\Scripts\python.exe retrieval\web_app.py
```

- **Mong đợi:** in `Sẵn sàng: http://127.0.0.1:8314` và tự mở trình duyệt. Nhấn `Ctrl+C` để tắt.
- **Đầu ra:** nhật ký tìm và nộp ở `data/runtime/search_logs/searches.jsonl`.
- Không có tài khoản DRES vẫn tìm ảnh được: đóng hộp **Cấu hình DRES**, gõ đề rồi bấm **Tìm**.
- `.\tools\run_app.bat` cũng mở trang này và cho chọn cách tách đề: Qwen 4B, OpenAI hoặc theo luật.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không chạy hoặc mở Microsoft Store | Cài lại Python 3.12, tick **Add python.exe to PATH**, rồi mở cửa sổ PowerShell mới |
| Không tìm thấy `.venv\Scripts\python.exe` hoặc `.\tools\setup.bat` | Đang đứng sai thư mục: `cd` vào thư mục `Aries`. Đúng thư mục mà vẫn lỗi thì chạy lại `setup.bat` |
| `Chưa đăng nhập Hugging Face` | Làm lại bước 2 của phần Cài đặt |
| Tải dữ liệu bị ngắt hoặc báo `429` | Chạy lại đúng lệnh đó, file đã tải được giữ |
| `CUDA out of memory` | Đóng chương trình khác đang dùng GPU rồi chạy lại |
| Hiện `UserWarning: Recommended: pip install sacremoses` | Chỉ là cảnh báo, bỏ qua |
| `benchmark120.py` dừng vì `run-id` đã có | Đổi tên sau `--run-id`, ví dụ `chay-lai-2` |

## Cấu trúc

```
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
  search_engine.py         engine 3 lớp: layer1, layer2, layer3; model dịch + SigLIP2 (EmbeddingModels)
  build_search_index.py    dựng chỉ mục data/exports/search_index/
  web_app.py, index.html   web truy vấn + nộp DRES
  query.py                 truy vấn một câu từ dòng lệnh
  evaluate.py              thử nhanh trên dev_queries.json
  search_log.py            nhật ký mọi lần tìm/nộp: data/runtime/search_logs/searches.jsonl
  rank_report.py           sau buổi thi: dò hạng ảnh đúng trong nhật ký, xuất CSV + bảng Recall@K
  common.py                hằng số, đường dẫn, hàm dùng chung
experiments/             THỰC NGHIỆM: đo recall trên 120 câu, xem experiments/README.md
  benchmark120.py          chạy 120 câu trong benchmark120.jsonl, chấm điểm, ghi log
  logs/                    log các lần đo của v1, v2, v3
submission/              HỆ THỐNG NỘP BÀI: fetch_task.py (kéo đề), submit_task.py (đăng nhập, nộp bài DRES)
tools/                   các file .bat + huggingface_data.py (tải / đẩy dữ liệu HF)
data/                    (không vào git) dataset/ ảnh + mô tả của thầy, intermediate/ đầu ra trung gian, exports/ sản phẩm
docs/                    thiết kế
requirements.txt         thư viện máy local (setup.bat cài)
```

## Các file `.bat`

Tất cả nằm trong `tools/`.

| File | Việc |
|---|---|
| `setup.bat` | Tạo `.venv`, cài thư viện (torch CUDA nếu có GPU NVIDIA), cài viewer, tạo `.env` từ `.env.example` |
| `download_data.bat` | Tải `data/` từ HF. Không tham số thì hỏi; hoặc `--images download`, `--images skip`, `--images D:\anh` |
| `run_app.bat` | Web truy vấn + nộp DRES. Tự dựng chỉ mục nếu chưa có. `--no-browser` để không mở trình duyệt |
| `run_viewer.bat` | Viewer duyệt và sửa nhãn ở http://127.0.0.1:5173 (xem `labeling/label_viewer/README.md`) |
| `build_index.bat` | Dựng lại chỉ mục truy vấn sau khi caption hoặc nhãn đổi |
| `run_tests.bat` | Chạy toàn bộ test (pytest + viewer) |
| `upload_data.bat` | Chủ dữ liệu: đẩy `data/` lên HF. Hỏi xác nhận trước khi đẩy |

Bấm đúp để mở được. Mỗi file in việc đang làm và giữ cửa sổ mở khi kết thúc: `[XONG]` là chạy xong, `[CHƯA XONG]` là dừng vì lỗi
hoặc bị huỷ, lý do nằm ngay phía trên. Nhấn phím bất kỳ để đóng.

Mỗi file tự chuyển về gốc repo rồi gọi một lệnh Python/Node, nên cũng chạy tay được, ví dụ
`.venv\Scripts\python.exe retrieval\web_app.py`.

## Chọn cách tách đề

Chạy `tools\run_app.bat` và chọn chế độ dùng cho **Tách đề** và **Tìm ảnh**.

- `1` dùng Qwen 4B local. Trước lần đầu, tải model (khoảng 2,5 GB) và llama.cpp vào `.cache\ai-parser\`:

  ```powershell
  .venv\Scripts\hf.exe download bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf --local-dir .cache\ai-parser
  ```

  ```powershell
  Invoke-WebRequest https://github.com/ggml-org/llama.cpp/releases/download/b13815/llama-b13815-bin-win-vulkan-x64.zip -OutFile llama.zip
  ```

  ```powershell
  Expand-Archive llama.zip -DestinationPath .cache\ai-parser\llama.cpp
  ```

  App tự khởi động Qwen, hoặc dùng llama.cpp đang chạy sẵn trên cổng `8081`. Đã có sẵn file ở nơi khác thì chỉ đường dẫn qua `ARIES_SLM_SERVER`, `ARIES_SLM_MODEL`; đổi cổng qua `ARIES_SLM_PORT`.
- `2` dùng OpenAI `gpt-6.2-sol`. Sao chép `.env.openai.example` thành `.env.openai` ở gốc repo và điền giá trị `OPENAI_API_KEY`. Trình tách đề gửi văn bản đã đánh số đoạn đến OpenAI.
- `3` dùng OpenAI với cùng cấu hình API để viết lại theo metadata, gợi ý nhãn người và lọc cứng theo màu áo tách được. Nếu chưa có `metadata/metadata.json`, hãy chạy `.venv\Scripts\python.exe retrieval\build_metadata.py` sau khi chuẩn bị dữ liệu.
- `4` tách theo luật, chạy ngay sau khi có dữ liệu.

Ngay dưới ô đề, mỗi cụm người, nhóm, cảnh là một dòng sửa được tại chỗ; sửa xong bấm **Tìm lại** hoặc `Enter`. Ở đó bạn có thể nhập giờ ghi hình (`09` hoặc `09-11`), đặt số người tối thiểu và tối đa, chọn các nhãn phải có trong ảnh và gán một nhãn cho từng cụm người. Ô khung giờ để trống mặc định.

## Nhật ký buổi thi

`web_app.py` ghi mỗi lần tìm (câu truy vấn, bản sửa tay, danh sách id kết quả) và mỗi lần nộp
vào `data/runtime/search_logs/searches.jsonl`, kèm task DRES đang chạy và tên hệ thống (branch + commit; đặt
`SEARCH_SYSTEM=...` để đổi tên). Sau buổi thi, khi có đáp án (CSV `task,image_ids` theo taskId hoặc taskTemplateId,
hoặc JSON `{task: [id, ...]}`):

```powershell
.venv\Scripts\python.exe retrieval\rank_report.py --truth dap_an.csv
```

In bảng Recall@K (số chính: cửa sổ ±3 khung cùng giờ) và ghi `searches.csv`, `tasks.csv`, `summary.md` vào
`data/runtime/search_logs/report/`.

## Chạy lại pipeline gán nhãn từ ảnh gốc

<details>
<summary>Mười bước, chỉ cần khi có ảnh mới hoặc muốn làm lại nhãn</summary>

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

</details>

## Ghi chú

- Nhãn người duyệt trong `labeling/annotations/` (`approved.json`, `rejected.json`, `identity_names.json`,
  `custom_labels.json`, `manual_boxes.json`, `outfits.yaml`) là công sức không tái tạo được: commit sau mỗi đợt duyệt.
  `tools\download_data.bat` không bao giờ ghi đè các file này.
- Tên danh tính là nhãn riêng biệt: hai tên gần giống nhau là hai người khác nhau.
- `.env` chứa mật khẩu DRES và token: không commit.
