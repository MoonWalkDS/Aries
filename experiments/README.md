# Thực nghiệm: đo recall trên 120 truy vấn

Thư mục này có đủ script đo, 120 truy vấn kèm đáp án và log của các lần đo.

| Đường dẫn | Nội dung |
|---|---|
| `benchmark120.py` | Script đo: chạy cả 120 câu, chấm điểm, ghi log |
| `benchmark120.jsonl` | 120 truy vấn, mỗi dòng gồm `id`, `query`, `answer` (ID ảnh đúng) |
| `logs/<run-id>/` | Log của từng lần đo |

## Chạy lại

Cài đặt và tải dữ liệu theo [README ở gốc repo](../README.md#cài-đặt) trước. Sau đó đứng ở gốc repo và chạy:

```powershell
.venv\Scripts\python.exe experiments\benchmark120.py --run-id chay-lai
```

Lệnh in điểm ra màn hình và ghi log vào `experiments/logs/chay-lai/`. Trên máy đo mất khoảng 4 phút. Tên `run-id` đã có thì lệnh dừng để
không ghi đè log cũ, nên mỗi lần chạy hãy đặt tên khác.

Thêm `--parser slm` để tách đề bằng Qwen 4B, hoặc `--parser openai` để dùng OpenAI (có tính phí). Hai cách này cần
[chuẩn bị thêm](../README.md#chọn-cách-tách-đề).

## Kết quả

Tập ảnh gồm 5.000 ảnh. Mỗi câu có đúng một ảnh đúng và chấm theo đúng ID ảnh, nên Recall@K bằng Hit@K.

| Log | Cấu hình | R@1 | R@5 | R@10 | R@20 | MRR@20 |
|---|---|---:|---:|---:|---:|---:|
| [`v1-soft-r2`](logs/v1-soft-r2/) | v1, tách theo luật, lọc mềm | .2417 | .4083 | .5167 | .6333 (76/120) | .3268 |
| [`v1-hard-r2`](logs/v1-hard-r2/) | v1, tách theo luật, lọc cứng | .2417 | .4083 | .5167 | .6333 (76/120) | .3268 |
| [`v2-count01`](logs/v2-count01/) | v2 mặc định, tách bằng Qwen 4B: `COUNT_BONUS=0.01`, `NEIGHBOR_SPAN=0` | .2000 | .4333 | .5000 | .6083 (73/120) | .3102 |
| [`v2-base`](logs/v2-base/) | v2: `COUNT_BONUS=0`, `NEIGHBOR_SPAN=0` | .1667 | .4000 | .5000 | .5833 (70/120) | .2787 |
| [`v2-count02`](logs/v2-count02/) | v2: `COUNT_BONUS=0.02`, `NEIGHBOR_SPAN=0` | .2000 | .4583 | .5083 | .6083 (73/120) | .3200 |
| [`v2-neighbor3`](logs/v2-neighbor3/) | v2: `COUNT_BONUS=0`, `NEIGHBOR_SPAN=3` | .1667 | .3500 | .4250 | .5083 (61/120) | .2567 |
| [`v2-combined`](logs/v2-combined/) | v2: `COUNT_BONUS=0.01`, `NEIGHBOR_SPAN=3` | .2000 | .3833 | .4250 | .5333 (64/120) | .2864 |
| [`v3-rule-final`](logs/v3-rule-final/) | **v3, tách theo luật, mã nguồn trong repo này** | .2417 | .4083 | .5167 | .6333 (76/120) | .3268 |
| [`v3-rule-r2`](logs/v3-rule-r2/) | v3, tách theo luật, lần đo trước | .2417 | .4083 | .5167 | .6333 (76/120) | .3268 |
| [`v3-qwen-r1`](logs/v3-qwen-r1/) | v3, tách bằng Qwen 4B | .2583 | .4417 | .5083 | .5833 (70/120) | .3432 |
| [`v3-chatgpt-r1`](logs/v3-chatgpt-r1/) | v3, tách bằng GPT-6 | .2667 | .4417 | .5083 | .5917 (71/120) | .3424 |

- `v3-rule-final` đo bằng chính script và mã nguồn trong repo này. Chạy lại lệnh ở trên sẽ so được với dòng này.
- Các dòng v1 và v2 đo trên nhánh [`v1`](https://github.com/MoonWalkDS/Aries/tree/v1) và [`v2`](https://github.com/MoonWalkDS/Aries/tree/v2)
  của repo Aries. Mã của hai bản đó không nằm ở đây.
- v2 mặc định là `v2-count01`. Bốn dòng v2 còn lại đổi mức cộng điểm khi khớp số người (`COUNT_BONUS`) và số khung lân cận (`NEIGHBOR_SPAN`).
- `v3-chatgpt-r1` tách đề bằng GPT-6: đề và prompt được dán tay vào giao diện ChatGPT, không qua chế độ OpenAI của app. Tên model do người
  chạy cung cấp.
- Với 120 câu, chênh lệch vài câu chưa đủ để kết luận cấu hình nào tốt hơn hẳn.

## Đọc log

| File | Nội dung |
|---|---|
| `config.json` | Lệnh, commit, cấu hình, phiên bản thư viện và GPU lúc chạy |
| `queries.jsonl` | Từng câu: ảnh đúng (`answer`), hạng (`rank`, 0 là ngoài top 20), thời gian (ms), lỗi, và 20 ảnh đầu (`top20`) |
| `summary.json` | Điểm tổng. Có `q100` và `q20` thì đó là điểm của 100 câu đầu và 20 câu sau |
| `parsed.jsonl` | Kết quả tách đề từng câu, chỉ có ở `v3-qwen-r1` và `v3-chatgpt-r1` |
| `prompt.txt`, `chatgpt-goc.jsonl` | Prompt đã dán và câu trả lời gốc của ChatGPT, chỉ có ở `v3-chatgpt-r1` |

`commit` trong `config.json` là commit của repo [Aries](https://github.com/MoonWalkDS/Aries). Đường dẫn trong đó đã rút gọn về dạng tương đối; điểm
và kết quả từng câu giữ nguyên như lúc chạy. Các lần đo trước `v3-rule-final` dùng script riêng nên tên lệnh trong `config.json` khác.
