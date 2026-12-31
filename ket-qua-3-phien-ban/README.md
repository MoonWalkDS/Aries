# Kết quả tách đề và xếp hạng của V1, V2, V3 trên 120 truy vấn

| Phiên bản | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@20 |
|---|---|---|---|---|---|
| V1 (tách theo luật) | 0.2417 | 0.4083 | 0.5167 | 0.6333 | 0.3268 |
| V2 (mặc định, tách bằng Qwen) | 0.2000 | 0.4333 | 0.5000 | 0.6083 | 0.3102 |
| V3 + GPT-6 | 0.2667 | 0.4417 | 0.5083 | 0.5917 | 0.3424 |

Mỗi câu có đúng một ảnh đúng, nên Recall@K bằng Hit@K. Tập ảnh gồm 5.000 ảnh.

## Trong gói

- `ket-qua-3-phien-ban.xlsx`: bảng tổng hợp, so sánh từng câu, và một trang chi tiết cho mỗi phiên bản.
- `v1/`, `v2-mac-dinh/`, `v3-gpt6/`, mỗi thư mục có:
  - `parsed.jsonl`: kết quả tách đề của từng câu.
  - `queries.jsonl`: ảnh đúng, hạng (0 nghĩa là ngoài top 20) và 20 ảnh đầu.
  - `summary.json`: điểm tổng. `config.json`: commit và cấu hình lúc chạy.
- `benchmark120.jsonl`: 120 truy vấn và đáp án.

## Cần biết khi đọc

- V2 mặc định dùng `FINAL_COUNT_BONUS=0.01`, `FINAL_NEIGHBOR_SPAN=0`. V2 không tách riêng phần cảnh.
- V2 tách đề bằng Qwen3-4B. V3 tách đề bằng GPT-6: đề và prompt được dán tay vào giao diện ChatGPT, 30 câu mỗi lượt, rồi đưa kết quả qua bước kiểm tra và bộ xếp hạng của V3. Không dùng chế độ OpenAI API có sẵn của V3.
- Tên model GPT-6 do người chạy cung cấp, không có trong dữ liệu ChatGPT trả về. Kết quả gốc và prompt: `v3-gpt6/chatgpt-goc.jsonl`, `v3-gpt6/prompt.txt`.
- V3 + GPT-6 có 6 câu phải dùng bộ luật cho ít nhất một phần. Xem cột "Phần phải dùng bộ luật".
- `v1/parsed.jsonl` được tạo lại ngày 31/12 vì lần chấm không lưu phần này. V1 đã có commit mới hơn lần chấm (`56bd2f0`), nhưng `query_parser.py` không đổi giữa hai commit. Hàm này chạy theo luật nên cho cùng kết quả mỗi lần.
- `metadata.json` của V2 được dựng lại bằng code V2. Điểm V2 ở đây lệch so với bảng ngày 30/11; chưa xác định được nguyên nhân.
