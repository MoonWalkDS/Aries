# Các notebook đã chạy trên Kaggle

Mã nguồn của 11 lần chạy gán nhãn và thử nghiệm trong tháng 11/2026, giữ nguyên như trên Kaggle để đối chiếu. Muốn chạy lại
thì dùng hai notebook mẫu trong [`labeling/pipeline/notebooks/`](../labeling/pipeline/notebooks/). Các file dưới đây viết cho
cấu trúc thư mục cũ (`labeling_code.zip`) và cần dataset riêng tư trên Kaggle, nên không chạy được ngay.

| File | Ngày chạy | Thời lượng | Nội dung |
|---|---|---|---|
| `castle5000-labeling-smoke-run.py` | 10/11/2026 | 11 phút | Chạy thử gán nhãn trên 5 ảnh |
| `castle-enrich-smoke-run.ipynb` | 11/11/2026 | 3 phút | Chạy thử embedding, cắt ảnh người và vùng |
| `castle-vlm-review.ipynb` | 12/11/2026 | 225 phút | VLM duyệt nhãn vòng đầu |
| `castle-vlm-fridge.ipynb` | 12/11/2026 | 16 phút | VLM duyệt vùng tủ lạnh |
| `castle-vlm-fill-rois.ipynb` | 12/11/2026 | 283 phút | VLM gán nhãn các vùng bếp |
| `castle-vlm-fill-people.ipynb` | 12/11/2026 | 261 phút | VLM gán hành động cho người. **Lỗi** ở bước gộp vì thiếu `image_ids.json` |
| `castle-vlm-fill-people-rerun.ipynb` | 13/11/2026 | 259 phút | Chạy lại notebook trên, bỏ bước gộp. Chạy xong |
| `castle-vlm-attrs-test.ipynb` | 13/11/2026 | 12 phút | Chạy thử thuộc tính ngoại hình trên 50 ảnh cắt |
| `castle-vlm-attrs.ipynb` | 13/11/2026 | 389 phút | Thuộc tính ngoại hình, 9.030 ảnh cắt |
| `castle-vlm-rois3.ipynb` | 13/11/2026 | 62 phút | Chạy lại vùng bếp nấu, khu sinh hoạt, thùng rác |
| `aries-grounded-pilot-266403bb-run.ipynb` | 28/11/2026 | 291 phút | Thử nghiệm quan hệ người và vật. Vài mẫu bị cắt JSON giữa chừng |

- Ngày chạy theo giờ Kaggle trả về. Thời lượng lấy từ log.
- Không có notebook của lần chạy embedding đủ 5.000 ảnh.
- Nhãn cuối còn qua bước người duyệt và gộp, nên không trùng hoàn toàn với kết quả của các lần chạy này.
