# Multimodal AI-Based Synthetic Media Detection System

A React + FastAPI application for AI-assisted screening of facial images and videos using the project's fine-tuned ResNet18 model.

## Important: add your trained model files

The ZIP intentionally does not contain trained weights. Add these two files from your Kaggle notebook:

1. `best_regularized_resnet18.pth` → `backend/models/best_regularized_resnet18.pth`
2. `face_detection_yunet_2023mar.onnx` → `backend/weights/face_detection_yunet_2023mar.onnx`

The backend expects the regularized ResNet18 architecture used in the notebook:

```python
model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(512, 2)
)
```

Class mapping is **0 = Fake, 1 = Real**. The inference transform is resize to 224×224 and ImageNet normalization, matching the notebook's validation/test transform. YuNet uses the largest detected face with a 20% margin.

## 1. Backend setup

Use Python 3.10 or 3.11. Open a terminal in the project root:

```bash
cd backend
python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch installation fails, install the correct CPU or CUDA build from the official PyTorch installation selector, then install the remaining requirements.

Start the API:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Check:
- API health: http://127.0.0.1:8000/health
- Interactive API docs: http://127.0.0.1:8000/docs

## 2. Frontend setup

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal, normally http://localhost:5173.

If your backend runs at a different URL, create `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:8000
```

Restart the frontend after changing `.env`.

## 3. Supported endpoints

- `POST /api/predict/image` — multipart form field named `file`
- `POST /api/predict/video` — multipart form field named `file`

Video analysis samples up to 10 evenly spaced frames, detects the largest face in each sampled frame, predicts each face crop, and averages the Fake probabilities from frames where a face was found. The overall threshold is 0.5.

## 4. Limitations and research reporting

- This is a research prototype, not a forensic certification tool.
- The model was trained on a small balanced subset of Celeb-DF v2. Performance on unrelated datasets, real-world camera footage, unusual lighting, low-resolution media, or multiple-face scenes may differ.
- The image endpoint analyzes the largest detected face only.
- The video endpoint uses sampled frames and mean probability aggregation. It is not the CNN+LSTM model.
- A high Fake probability is a model score, not proof that media is manipulated. A high Real probability is not proof of authenticity.
- The current project is visual-only; it does not yet analyze audio.

## 5. Troubleshooting

**Checkpoint not found:** Verify the `.pth` filename and location exactly.

**YuNet file not found:** Verify the `.onnx` filename and location exactly.

**`FaceDetectorYN` is missing:** Ensure `opencv-contrib-python` is installed. Avoid installing both `opencv-python` and `opencv-contrib-python` in the same environment; if necessary uninstall both and reinstall only `opencv-contrib-python`.

**Model checkpoint loading error:** Confirm you exported the `best_regularized_resnet18.pth` checkpoint, not the EfficientNet or CNN+LSTM checkpoint. The classifier must be Dropout(0.4) followed by Linear(512, 2).

**No face detected:** Try a clear, front-facing image or video with a sufficiently large visible face.

**Frontend cannot connect:** Start the backend on port 8000 and ensure the browser is using the expected frontend URL.
