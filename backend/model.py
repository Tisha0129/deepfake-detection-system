from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_regularized_resnet18.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Must match the preprocessing used for validation/test in the Kaggle notebook.
INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

_model = None


def load_model():
    """Load the trained ResNet18 once and reuse it for requests."""
    global _model
    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}. "
            "Copy best_regularized_resnet18.pth from Kaggle into backend/models/."
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(512, 2)
    )

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        # Supports either a raw state_dict or a checkpoint dictionary.
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        # Remove DataParallel prefix if present.
        checkpoint = {
            key.replace("module.", "", 1): value
            for key, value in checkpoint.items()
        }
        model.load_state_dict(checkpoint)
    except Exception as exc:
        raise RuntimeError(
            "Could not load the checkpoint. Ensure it is the regularized "
            "ResNet18 checkpoint with Dropout(0.4) + Linear(512, 2). "
            f"Original error: {exc}"
        ) from exc

    model.to(DEVICE)
    model.eval()
    _model = model
    return _model


def predict_face_crop(face_rgb):
    """Return class probabilities for a NumPy RGB face crop."""
    from PIL import Image
    import numpy as np

    model = load_model()
    if not isinstance(face_rgb, Image.Image):
        face_rgb = Image.fromarray(np.asarray(face_rgb).astype("uint8"))
    tensor = INFERENCE_TRANSFORM(face_rgb.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

    # Training labels: 0 = Fake, 1 = Real.
    return {"fake_probability": float(probs[0]), "real_probability": float(probs[1])}
