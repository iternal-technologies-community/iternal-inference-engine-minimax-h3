# External Face Detector Weights (Optional — Track 4.4 Only)

No third-party binary weights are bundled in this repository.

If you run `opt_h3_gb10/exp_p3_t44_distant_face_and_text_lab.py` (which uses OpenCV's YuNet face detector for distant-face sharpness benchmarking), download `face_detection_yunet_2023mar.onnx` from the official OpenCV Zoo repository (MIT / Apache-2.0):

```bash
curl -L -o opt_h3_gb10/weights/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```
