import cv2
from datetime import timedelta


def format_timestamp(seconds: int) -> str:
    """Convertit un nombre de secondes en format HH:MM:SS."""
    return str(timedelta(seconds=int(seconds))).zfill(8)


def extract_frames_1fps(video_source):
    """
    Générateur qui lit une vidéo ou webcam et renvoie 1 frame par seconde en RAM.
    Détruit la référence mémoire dès le passage à la seconde suivante (RGPD).

    Yields:
        tuple: (timestamp_str, second_idx, frame_bgr)
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise ValueError(f"Impossible d'ouvrir la source vidéo : {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0  # Valeur de secours (ex: webcam)

    frame_step = max(1, round(fps))
    frame_idx = 0
    second_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                timestamp_str = format_timestamp(second_idx)
                yield timestamp_str, second_idx, frame
                second_idx += 1

            # Suppression immédiate de la frame en RAM (conformité RGPD)
            del frame
            frame_idx += 1
    finally:
        cap.release()