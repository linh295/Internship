# Spatio-Temporal Consistency for Deepfake Video Detection

Project này chuẩn bị dữ liệu cho mô hình 2 nhánh:
- Spatial branch: RGB frame
- Temporal branch: Frame Difference $D_t = |I_t - I_{t-1}|$

## 1) Cấu trúc preprocessing

- `preprocessing/metadata.py`: làm sạch metadata gốc, chuẩn hóa nhãn và đường dẫn
- `preprocessing/split.py`: chia `train/val/test` theo `group_id` để giảm data leakage
- `preprocessing/sequence_builder.py`: trích xuất frame + frame difference theo sequence
- `preprocessing/pipeline.py`: chạy end-to-end và tạo sequence manifest (`csv` + `jsonl`)
- `main.py`: CLI để chạy từng bước hoặc full pipeline

## 2) Cài dependencies

```bash
pip install -e .
```

## 3) Chạy từng bước

### Bước A - Clean metadata

```bash
python main.py clean-metadata \
	--dataset-root "FaceForensics++_C23 2" \
	--metadata-csv "FaceForensics++_C23 2/csv/FF++_Metadata_Shuffled.csv" \
	--output-csv artifacts/clean_metadata.csv \
	--min-frames 16
```

### Bước B - Tạo split

```bash
python main.py build-splits \
	--clean-csv artifacts/clean_metadata.csv \
	--output-csv artifacts/split_metadata.csv \
	--train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --seed 42
```

### Bước C - Build sequence dataset

```bash
python main.py build-sequences \
	--split-csv artifacts/split_metadata.csv \
	--dataset-root "FaceForensics++_C23 2" \
	--output-dir artifacts/sequences \
	--sequence-length 8 \
	--stride 2 \
	--max-seq-per-video 8 \
	--max-videos 0 \
	--face-align \
	--resize-width 224 --resize-height 224
```

## 4) Chạy toàn pipeline một lệnh

```bash
python main.py run-all \
	--dataset-root "FaceForensics++_C23 2" \
	--metadata-csv "FaceForensics++_C23 2/csv/FF++_Metadata_Shuffled.csv" \
	--artifact-dir artifacts \
	--face-align
```

## 4.1) Chạy pipeline bằng file config (không cần truyền nhiều argument)

Sửa các tham số trong `pipeline_config.toml`, sau đó chạy:

```bash
python main.py run-all-config
```

Nếu muốn dùng file config khác:

```bash
python main.py run-all-config --config your_config.toml
```

## 5) Output sau preprocessing

- `artifacts/clean_metadata.csv`: metadata đã chuẩn hóa
- `artifacts/split_metadata.csv`: metadata + split + group_id
- `artifacts/sequences/`:
	- Thư mục sequence theo `split/method/video_id/seq_xxx`
	- `sequence_manifest.csv`
	- `sequence_manifest.jsonl`
- `artifacts/preprocessing_stats.md`: bảng thống kê sau preprocessing

Manifest có các trường chính:
- `sequence_id`, `split`, `method`, `label`
- `frame_indices`
- `frame_paths` (chuỗi path cách nhau bởi `;`)
- `diff_paths` (chuỗi path cách nhau bởi `;`)

`--max-videos` dùng để chạy thử trên một phần dữ liệu trước khi chạy full dataset.

## 6) Tạo bảng thống kê

```bash
python main.py report-stats \
	--clean-csv artifacts/clean_metadata.csv \
	--split-csv artifacts/split_metadata.csv \
	--sequence-csv artifacts/sequences/sequence_manifest.csv \
	--output-md artifacts/preprocessing_stats.md
```
# Internship
