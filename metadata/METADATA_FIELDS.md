# metadata.json: mô tả các trường

Tạo bằng `.venv\Scripts\python.exe retrieval\build_metadata.py` từ `data/exports/castle_dataset.jsonl` (kết quả của
"Gộp dữ liệu"), caption tiếng Việt (`data/exports/caption/captions.jsonl`) và bảng của thầy
(`data/dataset/raw/teacher_metadata.csv`). Bản hiện tại: 5.000 ảnh, 14.164 người (12.724 box máy dò, 1.440 box tự vẽ).

Cấu trúc: một object JSON, khoá là tên file ảnh `"HH_FRAME.jpg"` (ví dụ `"08_1002.jpg"`), giá trị là bản ghi của ảnh.
Tên nộp lên DRES: `day1_Kitchen_HH_FRAME` (có sẵn ở `thay.imageID`).

Quy ước chung:
- Trường có hậu tố `_en` hoặc giá trị tiếng Anh là mã gốc của bộ nhãn; trường không hậu tố là tiếng Việt.
- `null` = không có thông tin (không phải "không"). Danh sách rỗng `[]` = đã xét và không có gì.
- Mọi nhãn đều kèm **nguồn** để phân biệt nhãn người duyệt với nhãn máy:

| Giá trị nguồn | Nghĩa |
|---|---|
| `human` | người duyệt gán hoặc xác nhận trên web gán nhãn |
| `person` | (tên) người duyệt đặt tên riêng cho đúng người này |
| `cluster` | (tên) người duyệt đặt tên cho cả cụm chứa người này |
| `model` | (tên) mô hình học từ tên người duyệt đoán, xác suất ≥ 0,6 |
| `fused` | (hành động) mô hình gộp VLM + SigLIP + vùng + câu của thầy, học từ nhãn người duyệt; đã thay nhãn VLM |
| `vlm` | VLM (Qwen2.5-VL) gán, chưa ai duyệt |
| `suggested`, `seed` | (trạng thái vùng) máy gợi ý theo độ giống, chưa ai duyệt |
| `outfit` | (ngoại hình) lấy theo tên người từ bảng trang phục `labeling/annotations/outfits.yaml` do người duyệt soát |
| `inherited` | (đồ vật theo vùng) chép từ ảnh gần nhất phía trước cùng giờ có nhãn (`tu_anh`) |

Độ tin tham khảo (đo chéo trên nhãn người duyệt, 28/11): tên do mô hình đoán đúng khoảng 93,8% (bỏ từng giờ ra kiểm
tra), phần prob ≥ 0,6 đúng 97,5%; hành động của mô hình gộp đúng 67,6%, VLM một mình 13,4%.

## Trường của ảnh

| Trường | Kiểu | Mô tả |
|---|---|---|
| `anh` | str | mã ảnh `HH_FRAME` |
| `gio` | str | giờ `HH` (08–20) |
| `so_nguoi` | int | số người trong ảnh = số phần tử của `nguoi` (box máy dò chưa bị xoá + box tự vẽ) |
| `danh_sach_nguoi` | list[str] | mỗi người một câu tiếng Việt: chủ ngữ + trang phục + hành động + vị trí (định dạng của Nam, engine SLM đọc) |
| `vat_the_trang_thai` | list[str] | tiếng Việt, bỏ trùng: tên 10 vùng cố định của bếp, trạng thái các vùng, tên đồ vật máy dò thấy |
| `so_nguoi_thay` | int | số người theo bảng của thầy (`class_count.person`) |
| `ten_nguoi` | list[str] | tên các người có tên trong ảnh (theo thứ tự trong `nguoi`) |
| `nguoi` | list[object] | từng người, xem bảng dưới |
| `vat_the` | list[object] | đồ vật máy dò (RT-DETR, OWLv2) thấy: `{ten, ten_en, so_luong}`, nhiều nhất trước; đồ vật đứng yên cả giờ đã bị bỏ |
| `trang_thai_vung` | list[object] | trạng thái các vùng có nhãn, xem bảng dưới |
| `do_vat_theo_vung` | list[object] | đồ vật người gán theo vùng ở trang Đồ vật, xem bảng dưới |
| `caption` | str | mô tả cả ảnh bằng tiếng Việt do VLM viết |
| `mo_ta_thay` | str | mô tả tiếng Anh của thầy |
| `thay` | object | nguyên dòng bảng của thầy: `imageID, owner, day, hour, frame, class, class_count, description` (chuỗi, `class` và `class_count` là JSON dạng chuỗi) |
| `goc` | object | nguyên bản ghi `castle_dataset.jsonl` của ảnh (đầy đủ nhất, tiếng Anh): `image_id, hour, num_people, people[], rois{}, manual[], objects[], region_objects{}` |

## Trường của một người (`nguoi[]`)

| Trường | Kiểu | Mô tả |
|---|---|---|
| `id` | str | `HH_FRAME_pNN` (box máy dò) hoặc `HH_FRAME_mNN` (box tự vẽ) |
| `ten` | str \| null | người này là ai: một trong 15 tên (là nhãn phân biệt, tên giống nhau vẫn là người khác nhau): Áo len 2 màu, Áo len xám đậm, Áo len đen, Áo thun xanh đen, Áo khoác xanh đen có in hình, Caro đỏ xanh, caro xanh trắng, Linh, Nam áo thun trắng, Nư áo đen, Nữ áo trắng, Sơ mi xanh, Sơ mi xám trơn (hơi xanh xẫm), sơ mi trắng, áo khoác xám cao |
| `nguon_ten` | str \| null | `person`, `cluster`, `model` (xem bảng nguồn); `null` khi chưa có tên |
| `ten_du_doan` | str \| null | tên mô hình đoán (kể cả khi không dùng vì xác suất thấp hoặc người duyệt đặt tên khác) |
| `xac_suat_ten` | float \| null | xác suất của `ten_du_doan` (0–1) |
| `ten_theo_vet` | bool | `ten_du_doan` lấy theo vệt: cùng người ở các khung liền kề (crop riêng lẻ mô hình phân vân) |
| `cum` | str \| null | mã cụm ngoại hình dùng khi đặt tên (`nXX` cụm theo tên, `uXX` cụm chưa chắc) |
| `gioi_tinh` | str \| null | `male` / `female` |
| `mo_ta` | str \| null | mô tả trang phục tiếng Việt của người này (theo tên, từ bảng trang phục) |
| `ngoai_hinh` | object \| null | thuộc tính cố định, tiếng Anh: `gender, age, hair, top, top_color, top_pattern, bottom, bottom_color, headwear, glasses, apron` |
| `nguon_ngoai_hinh` | str \| null | `outfit` (theo tên, người duyệt soát) hoặc `vlm` (mô tả từng crop) |
| `ghi_chu_trang_phuc` | str \| null | ghi chú phân biệt người dễ nhầm (ví dụ "Dễ nhầm với 'Áo len đen'…") |
| `dang_cam` | list[str] \| null | đồ đang cầm (VLM, theo từng ảnh); `null` với box tự vẽ |
| `huong` | str \| null | hướng người so với camera: `front, back, side, top, partial` (VLM); `null` với box tự vẽ |
| `hanh_dong` | str \| null | hành động tiếng Việt (hoặc chữ tự gõ khi `hanh_dong_tu_go`) |
| `hanh_dong_en` | str \| null | mã lớp tiếng Anh (17 lớp, bảng dưới); là chữ tự gõ khi `hanh_dong_tu_go` |
| `nguon_hanh_dong` | str | `human`, `fused`, `vlm` |
| `hanh_dong_tu_go` | bool | người duyệt tự gõ vì không lớp nào khớp |
| `hanh_dong_vlm` | str \| null | nhãn VLM cũ khi mô hình gộp đã thay (`nguon_hanh_dong = fused`) |
| `vi_tri` | str \| null | vùng người đang đứng, tiếng Việt |
| `vung` | str \| null | mã vùng (bảng dưới); `null` khi không nằm đủ trong vùng nào (≥ 35% diện tích box) |
| `box` | [x1, y1, x2, y2] | toạ độ pixel trên ảnh gốc 1280×720 |
| `nguon_box` | str | `detector` (máy dò RT-DETR) hoặc `manual` (người vẽ tay, thường là người máy dò bỏ sót) |
| `diem_do` | float \| null | điểm tin của máy dò; `null` với box tự vẽ |

17 lớp hành động (`hanh_dong_en` → `hanh_dong`): standing idle → đứng không làm gì; walking → đang đi; preparing food →
sơ chế, chuẩn bị đồ ăn; cooking at the stove → nấu ăn trên bếp; washing dishes → rửa chén bát; opening the refrigerator →
mở tủ lạnh; carrying something → đang mang, bê đồ; talking → đang nói chuyện; making a hot drink → pha trà, pha cà phê;
getting items from a cabinet → lấy đồ trong tủ, ngăn kéo; eating → đang ăn; drinking → đang uống; using a phone → dùng
điện thoại; using a laptop → dùng máy tính xách tay; sitting → đang ngồi; cleaning → lau dọn; throwing away trash → vứt rác.

10 vùng (`vung` → `vi_tri`): stove → bếp nấu và lò nướng; oven_towel → khăn treo ở cửa lò và tủ bên phải; counter_left →
mặt bàn bếp bên trái bếp nấu; sink → bồn rửa trên đảo bếp; island → mặt đảo bếp; trash → thùng rác; fridge → tủ lạnh;
coffee_corner → góc pha cà phê; living_area → khu ghế sofa cạnh cửa sổ; floor_front → sàn và bàn thấp phía trước.

## Trạng thái vùng (`trang_thai_vung[]`)

| Trường | Mô tả |
|---|---|
| `vung` | tên vùng tiếng Việt |
| `vung_ma` | mã vùng (như trên) |
| `trang_thai` / `trang_thai_en` | trạng thái tiếng Việt / mã tiếng Anh (ví dụ "tủ lạnh mở" / `fridge open`) |
| `nguon` | `human`, `vlm`, `suggested`, `seed` |
| `tu_go` | người duyệt tự gõ |
| `thay_doi` | vùng khác ảnh nền của giờ đó; `false` = trạng thái lấy theo ảnh nền của giờ |
| `chuyen_dong` | mức khác ảnh nền (0–1) |

## Đồ vật theo vùng (`do_vat_theo_vung[]`)

| Trường | Mô tả |
|---|---|
| `vung` | vùng do người vẽ trên trang Đồ vật ("Bàn bếp", "Bàn pha cà phê") |
| `do_vat` | đồ vật có trong vùng; danh sách rỗng = đã xem, vùng trống |
| `co_box` | đồ vật có vẽ box trong vùng (box nằm trong `goc.region_objects`) |
| `nguon` | `human` (gán ở chính ảnh này) hoặc `inherited` |
| `tu_anh` | ảnh nguồn của nhãn |

## Bản ghi gốc (`goc`)

Nguyên văn `castle_dataset.jsonl`, giữ mọi thứ kể cả trường không có ở trên: điểm và nguồn của từng đồ vật máy dò
(`objects[]: id, label, box, score, source = rtdetr | owlv2`), trạng thái mọi vùng kể cả vùng chưa có nhãn, box đồ vật
theo vùng, và với mỗi người: `identity.predicted.margin` (chênh xác suất tên 1 và tên 2), `outfit` đầy đủ (gồm
`stripe_direction, top_color_upper, top_color_lower`).
