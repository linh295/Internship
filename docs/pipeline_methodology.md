# Data Preprocessing Pipeline (Methodology)

Sơ đồ dưới đây mô tả luồng tiền xử lý dữ liệu cho bài toán Spatio-Temporal Deepfake Detection.

```mermaid
flowchart TD
    A[Input Dataset<br/>FaceForensics++ CSV + Video Files] --> B[1. Clean Metadata<br/>metadata.py]
    B --> B1[Output: clean_metadata.csv]

    B1 --> C[2. Grouped Split<br/>split.py]
    C --> C1[Output: split_metadata.csv<br/>split=train/val/test]

    C1 --> D[3. Sequence Sampling<br/>pipeline.py + sequence_builder.py]
    D --> D1[Select start indices<br/>sequence_length, stride, max_seq_per_video]
    D1 --> E[4. Frame Extraction]
    E --> E1[Resize frames<br/>resize_width x resize_height]

    E1 --> F[5. Temporal Signal Construction]
    F --> F1[Compute frame difference<br/>D_t = |I_t - I_(t-1)|]

    F1 --> G[6. Save Sequence Artifacts]
    G --> G1[Directory structure<br/>split/method/video_id/seq_xxx]
    G --> G2[sequence_manifest.csv]
    G --> G3[sequence_manifest.jsonl]

    B1 --> H[7. Statistics Report<br/>stats.py]
    C1 --> H
    G2 --> H
    H --> H1[preprocessing_stats.md]
```

## Artifact Summary

- clean_metadata.csv: metadata chuẩn hóa (label, method, video path, num_frames)
- split_metadata.csv: metadata + group_id + split
- sequences_debug/: frame JPEG + diff JPEG theo từng sequence
- sequence_manifest.csv/jsonl: index cho training/inference
- preprocessing_stats.md: bảng thống kê sau tiền xử lý

## Optional Extensions

- Face Detection (RetinaFace): chèn giữa bước 4 và bước 5
- Face Alignment (optional): sau detection, trước resize/fusion
