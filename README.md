# 🚗 Vehicle Detection in Bad Weather (YOLO26)

An interactive computer vision web application powered by **YOLO26** and **Streamlit** for detecting vehicles under challenging weather conditions.

**Live Demo:** [https://vehicle-detection-yolo26.streamlit.app/](https://vehicle-detection-yolo26.streamlit.app/)  
**Presentation Deck:** [https://dwulx9v.shrz.in/](https://dwulx9v.shrz.in/)

**Made by:** Radit (`24.K1.0042`) · Vincent (`24.K1.0065`) · Fico (`24.K3.0014`)

---

## 🧭 Background: Experiment Notebook & Presentation Deck

Before building this web application, we conducted model benchmarking and dataset preparation to select the best lightweight detector for adverse weather:

- 📓 **Experiment Notebook** ([`notebook/vehicle_detection_notebook.ipynb`](notebook/vehicle_detection_notebook.ipynb))  
  Covers the end-to-end research and evaluation pipeline—data auditing, training/validation setup, and head-to-head comparison between **YOLOv8n**, **YOLO11n**, and **YOLO26n**—which served as the foundation for selecting `YOLO26n` (`best.pt`) for deployment.
- 📊 **Presentation Deck** ([`presentation/vehicle_detection_deck.html`](presentation/vehicle_detection_deck.html) · [Live View](https://dwulx9v.shrz.in/))  
  Summarizes the problem statement, methodology, comparative metrics across YOLOv8n, YOLO11n, and YOLO26n, and final conclusions before transitioning the winning model into this interactive Streamlit app.

---

## ✨ Key Features

- **Image Upload & Validation:** Drag-and-drop or browse JPG, JPEG, and PNG images (up to 5 MB per image) with format and dimension checks.
- **Confidence Threshold Control:** Interactive slider (`0.05`–`0.95`, step `0.05`, default `0.25`) passed directly into YOLO26 inference.
- **Side-by-Side Visual Comparison:** Unmodified original image alongside the annotated detection result with bounding boxes, class labels, and confidence scores.
- **Analytics Dashboard:** Displays total detections, a dynamic vehicle class distribution bar chart, and a per-object detection details table (`No.`, `Class`, `Confidence`, `Bounding Box`).
- **One-Click Download:** Export the annotated image as `vehicle_detection_result.jpg` without re-running inference.

---

## 🛠️ Technology Stack

| Layer | Technology |
|---|---|
| **Model & Inference** | Ultralytics YOLO26 (`best.pt`), PyTorch, Torchvision |
| **Web Interface** | Streamlit |
| **Image & Data Processing** | OpenCV (headless), Pillow (PIL), NumPy, Pandas |
| **Hosting** | Streamlit Community Cloud |

---

## 📂 Project Structure

```text
vehicle-detection-yolo26/
├── app.py                                      # Main Streamlit web application
├── best.pt                                     # Pre-trained YOLO26 weights (~5.3 MB)
├── requirements.txt                            # Python dependencies (CPU-only PyTorch)
├── packages.txt                                # Linux system libs for OpenCV on cloud
├── notebook/
│   └── vehicle_detection_notebook.ipynb        # YOLOv8n vs YOLO11n vs YOLO26n experiment notebook
├── presentation/
│   └── vehicle_detection_deck.html             # Interactive 16:9 presentation deck
└── README.md
```

---

## 💻 Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vinhartz06/vehicle-detection-yolo26.git
   cd vehicle-detection-yolo26
   ```

2. **Create and activate a virtual environment:**

   - **Windows (CMD):**
     ```cmd
     python -m venv .venv
     .venv\Scripts\activate.bat
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## 📖 How to Use

1. Upload a road or traffic image (JPG, JPEG, or PNG, max 5 MB).
2. Adjust the **Confidence Threshold** slider (default `0.25`) to filter predictions.
3. Click **Detect Vehicles** to run YOLO26 inference.
4. Inspect the side-by-side results, **Total Detections** card, **Vehicle Class Distribution** chart, and **Detection Details** table.
5. Click **Download Annotated Image** to save `vehicle_detection_result.jpg`.

---

## 🤖 Model Information & Limitations

- **Checkpoint:** `best.pt` (~5.3 MB), loaded once and cached via `@st.cache_resource`.
- **Class Names:** Retrieved dynamically from `model.names` at runtime.
- **CPU Inference:** Hosted on Streamlit Community Cloud's free shared CPU tier; inference is slower than dedicated GPU hardware, and inactive apps may sleep until visited.
- **Single-Image Mode:** Processes one uploaded image at a time (max 5 MB).

---

## 📄 Licensing

- Application code in this repository is provided for portfolio and academic demonstration use.
- **Ultralytics** is licensed under AGPL-3.0 (or a commercial Ultralytics license); see the [Ultralytics License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
- **Streamlit** is licensed under the Apache-2.0 License.
