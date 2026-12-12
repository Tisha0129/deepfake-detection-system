import cv2
from face_detector import largest_face_crop_bgr
from model import predict_face_crop


def predict_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("The uploaded image could not be decoded.")

    face_rgb = largest_face_crop_bgr(image)
    if face_rgb is None:
        raise ValueError(
            "No face was detected in this image. Please upload a clear image "
            "with a visible face."
        )

    scores = predict_face_crop(face_rgb)
    fake_probability = scores["fake_probability"]
    predicted_label = "Fake" if fake_probability >= 0.5 else "Real"

    return {
        "media_type": "image",
        "prediction": predicted_label,
        "fake_probability": round(fake_probability, 6),
        "real_probability": round(scores["real_probability"], 6),
        "decision_threshold": 0.5,
        "message": (
            "The model detected patterns associated with manipulated media."
            if predicted_label == "Fake"
            else "The model detected patterns more consistent with real media."
        ),
        "caveat": (
            "This is an AI-assisted screening result, not proof of authenticity. "
            "Model performance may vary on media sources unlike the training dataset."
        )
    }
