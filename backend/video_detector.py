import cv2
import numpy as np

from face_detector import largest_face_crop_bgr
from model import predict_face_crop

NUM_SAMPLED_FRAMES = 10
DECISION_THRESHOLD = 0.5


def _sample_frame_indices(frame_count: int, number: int):
    if frame_count <= 0:
        return []
    return np.linspace(0, frame_count - 1, num=min(number, frame_count)).round().astype(int).tolist()


def predict_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("The uploaded video could not be opened.")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    indices = _sample_frame_indices(frame_count, NUM_SAMPLED_FRAMES)

    frame_results = []
    for frame_index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            continue

        face_rgb = largest_face_crop_bgr(frame)
        if face_rgb is None:
            frame_results.append({
                "frame_index": int(frame_index),
                "timestamp_seconds": round(frame_index / fps, 3) if fps > 0 else None,
                "face_detected": False,
                "prediction": None,
                "fake_probability": None
            })
            continue

        scores = predict_face_crop(face_rgb)
        fake_probability = scores["fake_probability"]
        frame_results.append({
            "frame_index": int(frame_index),
            "timestamp_seconds": round(frame_index / fps, 3) if fps > 0 else None,
            "face_detected": True,
            "prediction": "Fake" if fake_probability >= DECISION_THRESHOLD else "Real",
            "fake_probability": round(fake_probability, 6)
        })

    cap.release()

    valid_scores = [
        item["fake_probability"]
        for item in frame_results
        if item["face_detected"] and item["fake_probability"] is not None
    ]

    if not valid_scores:
        raise ValueError(
            "No faces were detected in the sampled video frames. "
            "Try a video with a clearly visible face."
        )

    # Same video-level aggregation approach used in the notebook:
    # average the frame-level Fake probabilities.
    mean_fake_probability = float(np.mean(valid_scores))
    prediction = "Fake" if mean_fake_probability >= DECISION_THRESHOLD else "Real"

    return {
        "media_type": "video",
        "prediction": prediction,
        "fake_probability": round(mean_fake_probability, 6),
        "real_probability": round(1.0 - mean_fake_probability, 6),
        "decision_threshold": DECISION_THRESHOLD,
        "sampled_frames": len(indices),
        "frames_with_detected_faces": len(valid_scores),
        "frame_results": frame_results,
        "aggregation": "Mean Fake probability across sampled frames with detected faces",
        "caveat": (
            "This is an AI-assisted screening result, not proof of authenticity. "
            "Only sampled frames with detected faces contribute to the video score."
        )
    }
