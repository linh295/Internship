# Sanity Check Folder

Folder này chỉ phục vụ kiểm tra dữ liệu trước khi train.

## Mục tiêu kiểm tra

- Visualize sample để kiểm tra crop/khung mặt có hợp lý không
- Kiểm tra diff map có highlight motion
- Kiểm tra label có nhất quán với method
- Kiểm tra distribution theo split/label/method
- Kiểm tra tính toàn vẹn sequence (file tồn tại, số frame/diff đúng, stride ổn định)

## Chạy một lệnh cho toàn bộ sanity checks

```bash
python -m sanity_checks.run_all \
  --manifest-csv artifacts/sequences_debug/sequence_manifest.csv \
  --sequence-root artifacts/sequences_debug \
  --output-root sanity_checks/output \
  --num-samples 24 \
  --seed 42
```

## Output

- `sanity_checks/output/visual/`
  - Ảnh panel: frame_t-1, frame_t, diff_gray, diff_heatmap + metadata label
- `sanity_checks/output/distribution/`
  - `split_counts.csv`
  - `method_counts.csv`
  - `label_counts.csv`
  - `split_method_counts.csv`
- `sanity_checks/output/sequence/`
  - `sequence_issues.csv` (rỗng nghĩa là không phát hiện lỗi rule)

## Chạy từng check riêng

```bash
python -m sanity_checks.visualize_samples --manifest-csv artifacts/sequences_debug/sequence_manifest.csv --sequence-root artifacts/sequences_debug
python -m sanity_checks.check_distribution --manifest-csv artifacts/sequences_debug/sequence_manifest.csv
python -m sanity_checks.check_sequences --manifest-csv artifacts/sequences_debug/sequence_manifest.csv --sequence-root artifacts/sequences_debug
```
