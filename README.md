# Vehicle Detection in Bad Weather

A web-based computer vision application powered by **YOLO26** and **Streamlit** for detecting vehicles in challenging weather conditions.

**Made by:** Radit (`24.K1.0042`) - Vincent (`24.K1.0065`) - Fico (`24.K3.0014`)

## 1. Project Overview

This application provides an interactive web interface to run object detection on road and traffic images using a pre-trained YOLO26 model (`best.pt`). Users can upload images, tune the detection confidence threshold, compare the original and annotated outputs side by side, inspect per-class analytics, and download the annotated result.

## 2. Project Objectives

- Demonstrate practical vehicle detection under adverse weather conditions using a lightweight YOLO26 checkpoint.
- Provide a clean, responsive, and accessible web interface built with Streamlit.
- Offer immediate visual and quantitative feedback (bounding boxes, confidence scores, class distribution, and inference timing).
- Support zero-cost public deployment on **Streamlit Community Cloud**.

## 3. Features

- **Image Upload**: Drag-and-drop or file selection supporting JPG, JPEG, and PNG images with input validation.
- **Confidence Threshold Control**: Interactive slider (`0.05` to `0.95`, step `0.05`, default `0.25`) passed directly to YOLO26 inference.
- **Side-by-Side Comparison**: Unmodified original image alongside the annotated detection result with bounding boxes, class labels, and confidence percentages.
- **Analytics Dashboard**: Displays total detections, average confidence, selected threshold, unique detected classes, and model inference time in milliseconds.
- **Vehicle Class Distribution Chart**: Dynamic bar chart counting detections per class using labels retrieved directly from the model.
- **Detection Details Table**: Row-by-row breakdown of each detected object, its class, confidence percentage, and bounding box coordinates (`x1, y1, x2, y2`).
- **Download Annotated Image**: One-click download of the processed result as `vehicle_detection_result.jpg` without re-running inference.

## 4. Technology Stack

- **Python**: Core application language
- **Ultralytics**: YOLO26 model loading and inference
- **Streamlit**: Interactive web interface, caching, and charts
- **PyTorch & Torchvision**: Deep learning runtime backend
- **OpenCV (headless)**: Color space conversion
- **Pillow (PIL)**: Image loading, validation, and JPEG export
- **NumPy & Pandas**: Array handling and tabular analytics

## 5. How to Use the Application

1. **Upload an Image**: Drag and drop a JPG, JPEG, or PNG image into the upload area, or click **Browse files**.
2. **Set Confidence Threshold**: Adjust the slider (default `0.25`) to control how strictly detections are filtered.
3. **Run Detection**: Click **Detect Vehicles** to run YOLO26 inference.
4. **Inspect Results**: Review the side-by-side images, analytics KPI cards, class distribution chart, and detection details table.
5. **Download**: Click **Download Annotated Image** to save `vehicle_detection_result.jpg`.

For local testing and Streamlit Community Cloud deployment instructions, see [deploy.md](deploy.md).

## 6. Model Information

- **Model File**: `best.pt` (~5.3 MB)
- **Architecture**: YOLO26 (loaded via Ultralytics `YOLO`)
- **Class Names**: Retrieved dynamically from `model.names` at runtime.
- **Training Metrics, Dataset, & Hyperparameters**: Performance metrics (such as mAP, precision, recall), dataset details, and training parameters have not been provided for this checkpoint.

## 7. Limitations

- **CPU Inference Speed**: On Streamlit Community Cloud's free shared CPU tier, inference is slower than on dedicated GPU hardware.
- **Sleep Policy**: Free-tier Streamlit apps may go to sleep after periods of inactivity and take a short time to wake up on the next visit.
- **Confidence Sensitivity**: Very low thresholds may introduce false positives, while very high thresholds may miss partially occluded or distant vehicles in severe weather.
- **Single-Image Processing**: The interface processes one uploaded image at a time.

## 8. Licensing Information

- Application code in this repository is provided for demonstration and portfolio use.
- **Ultralytics** is licensed under the AGPL-3.0 (or commercial Ultralytics license); refer to the [Ultralytics License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for terms.
- **Streamlit** is licensed under the Apache-2.0 License.
- Users are responsible for ensuring compliance with the license terms of the underlying `best.pt` weights and any third-party dependencies.
