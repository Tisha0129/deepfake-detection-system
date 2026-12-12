from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent
YUNET_PATH = BASE_DIR / "weights" / "face_detection_yunet_2023mar.onnx"


def _create_detector(width: int, height: int):
    if not YUNET_PATH.exists():
        raise FileNotFoundError(
            f"YuNet model not found: {YUNET_PATH}. "
            "Copy face_detection_yunet_2023mar.onnx from Kaggle into backend/weights/."
        )
    # OpenCV YuNet API. Requires a recent opencv-contrib-python build.
    return cv2.FaceDetectorYN.create(
        str(YUNET_PATH), "", (width, height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000
    )


def largest_face_crop_bgr(frame_bgr, margin_ratio: float = 0.20):
    """
    Detect faces and return the largest face crop.
    Mirrors the notebook approach: largest face, 20% margin, square resize.
    Returns None if no face is detected.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    height, width = frame_bgr.shape[:2]
    detector = _create_detector(width, height)
    _, faces = detector.detect(frame_bgr)

    if faces is None or len(faces) == 0:
        return None

    # YuNet row: x, y, w, h, landmarks..., score
    face = max(faces, key=lambda item: float(item[2] * item[3]))
    x, y, w, h = [float(v) for v in face[:4]]

    margin_x = w * margin_ratio
    margin_y = h * margin_ratio
    x1 = max(0, int(x - margin_x))
    y1 = max(0, int(y - margin_y))
    x2 = min(width, int(x + w + margin_x))
    y2 = min(height, int(y + h + margin_y))

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
