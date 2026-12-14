# Deployment & Local Verification Guide (Streamlit Community Cloud)

This guide explains how to test the YOLO26 Vehicle Detection application locally and deploy it for free on **Streamlit Community Cloud**.

---

## Part 1: Local Testing & Verification

### 1. Create and Activate a Virtual Environment

Open a terminal inside the `vehicle-detection-yolo26` folder:

**Windows (CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Application

```cmd
streamlit run app.py
```

Streamlit will open your browser automatically (or print a URL such as `http://localhost:8501`).

### 4. Local Verification Checklist

Test each of the following in your browser:

1. **Startup & Model Loading**: Confirm `app.py` loads without errors and displays **Model Classes** under the **Detect Vehicles** button.
2. **Empty Input Handling**: Click **Detect Vehicles** without uploading an image and confirm a warning banner appears.
3. **Image Upload**: Upload a `.jpg`, `.jpeg`, or `.png` vehicle image.
4. **Inference & Side-by-Side Comparison**: Click **Detect Vehicles** and verify that **Original Image** stays unmodified while **Detection Result** shows bounding boxes, class labels, and confidence percentages.
5. **Confidence Threshold Slider**: Test `0.05` and `0.75` and confirm higher thresholds filter out lower-confidence detections.
6. **Analytics Dashboard**: Verify Total Detections, Average Confidence, Confidence Threshold, Unique Classes, and Inference Time (ms) update accurately.
7. **Class Distribution Chart & Details Table**: Confirm the bar chart only includes detected classes and the table shows `No.`, `Class`, `Confidence`, and `Bounding Box`.
8. **Download Annotated Image**: Click **Download Annotated Image** and verify `vehicle_detection_result.jpg` downloads with normal colors and without re-running inference.
9. **Zero-Detection Handling**: Set the threshold to `0.95` on an image with no high-confidence vehicles and confirm a clear warning message is shown instead of an error.

---

## Part 2: Deploy to Streamlit Community Cloud (Free)

Streamlit Community Cloud deploys directly from a **GitHub** repository for free.

### Step 1: Create a GitHub Repository & Push Files

1. Go to [https://github.com/new](https://github.com/new) and create a new **Public** repository (e.g., `vehicle-detection-yolo26`).
2. Upload (or `git push`) these files to the root of the repository:
   - `app.py`
   - `best.pt`
   - `requirements.txt`
   - `README.md`
   *(Optional: `deploy.md`)*

> **Note on `best.pt`:** `best.pt` is ~5.3 MB, which is well below GitHub's 25 MB web upload limit and 100 MB file limit, so **Git LFS is not required**.

### Step 2: Sign In to Streamlit Community Cloud

1. Visit [https://share.streamlit.io/](https://share.streamlit.io/).
2. Click **Continue with GitHub** and authorize Streamlit Community Cloud to access your public repositories.

### Step 3: Create and Deploy the App

1. On the Streamlit Community Cloud dashboard, click **Create app** (top right).
2. Choose **Deploy a public app from GitHub** (or **Yup, I have an app**).
3. Fill in the deployment settings:
   - **Repository**: Select `your-username/vehicle-detection-yolo26`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **App URL (optional)**: Choose a custom subdomain, e.g. `vehicle-detection-yolo26.streamlit.app`
4. Click **Deploy!**.

### Step 4: Monitor Build & Startup

1. Streamlit Community Cloud will provision a container, install all packages from `requirements.txt`, and run `streamlit run app.py`.
2. Click **Manage app** (bottom-right corner) to watch the live installation and server logs.
3. The first build usually takes a few minutes while PyTorch and Ultralytics install. Once finished, your app will be live at your `*.streamlit.app` URL.

### Step 5: Test the Deployed Application

1. Open your public `*.streamlit.app` URL.
2. Upload a test vehicle image (JPG, JPEG, or PNG).
3. Adjust the **Confidence Threshold** slider and click **Detect Vehicles**.
4. Verify the bounding boxes, KPI cards, class distribution bar chart, detection details table, and **Download Annotated Image** button.

### Step 6: Update the Application

1. Edit or upload updated files to your GitHub repository (via GitHub web editor or `git push`).
2. Streamlit Community Cloud detects new commits on `main` and automatically updates the running app.

---

## Step 7: Troubleshooting

| Problem | Likely Cause | Solution |
|---|---|---|
| `ModuleNotFoundError` | Missing dependency in `requirements.txt`. | Add the missing package to `requirements.txt` and push to GitHub. |
| `ImportError: libGL.so.1` | `opencv-python` was pulled in and needs system GL libraries. | `requirements.txt` uses `opencv-python-headless`. If a transitive dependency still asks for `libGL.so.1`, add a file named `packages.txt` to your repo root containing `libgl1` and `libglib2.0-0`, then reboot the app. |
| Model loading error (`FileNotFoundError`) | `best.pt` is missing or inside a subfolder. | Ensure `best.pt` is in the repository root next to `app.py`. |
| Invalid model checkpoint / YOLO26 error | Outdated `ultralytics` version. | Ensure `ultralytics>=8.3.0` is in `requirements.txt`. |
| Out-of-memory / Resource limit | Very large images or un-cached model loading. | `app.py` caches the model with `@st.cache_resource` so it loads only once; test with standard-resolution images. |
| Slow CPU inference | Running on free shared CPU hardware. | Expected on CPU; inference typically takes a few hundred milliseconds to a couple of seconds per image. |
| Incorrect image colors (blue/red swapped) | Mixing OpenCV BGR with RGB. | `app.py` converts `result.plot()` from BGR to RGB via `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` before display and JPEG export. |

---

## Step 8: Free Tier Limitations

When hosting on **Streamlit Community Cloud (Free Tier)**:

- **Shared CPU Resources**: Apps run on free shared CPU/RAM (no GPU).
- **App Sleep**: Apps that receive no traffic for an extended period go to sleep; visiting the URL wakes the app up (which takes a short startup delay).
- **Public Repositories**: Free apps deploy from public GitHub repositories.

---

## Official Documentation Links

- [Streamlit Community Cloud Documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud)
- [Deploy an App on Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)
- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
