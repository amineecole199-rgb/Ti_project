
import cv2
import mediapipe as mp
from pathlib import Path

from face_detector import MultiFaceDetector


# Chemins du projet
project_dir = Path(__file__).resolve().parents[1]
model_path = project_dir / "models" / "face_landmarker.task"
video_path = project_dir / "data" / "cours_test.mp4"


# Initialiser RetinaFace
detector = MultiFaceDetector(confidence_threshold=0.85)


# Configurer MediaPipe
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=5,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3
)


cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Impossible d'ouvrir la vidéo.")
    exit()


try:
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:

        for frame_number in range(0, 251, 25):

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()

            if not ret:
                print("Image illisible :", frame_number)
                continue

            faces = detector.detect_faces(frame)

            print(
                f"Image {frame_number} : "
                f"{len(faces)} visage(s) détecté(s) par RetinaFace"
            )

            for face in faces:

                crop = face["face_crop"]

                if crop is None or crop.size == 0:
                    continue

                rgb_crop = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_crop
                )

                result = landmarker.detect(mp_image)

                if not result.face_landmarks:
                    print(f"Visage {face['id']} : aucun landmark")
                    continue

                landmarks = result.face_landmarks[0]

                h, w = crop.shape[:2]

                # Dessiner les 478 points
                for point in landmarks:

                    x = int(point.x * w)
                    y = int(point.y * h)

                    cv2.circle(
                        crop,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )

                print(
                    f"Visage {face['id']} : "
                    f"{len(landmarks)} landmarks détectés"
                )

                display = cv2.resize(crop, (400, 400))

                cv2.imshow(
                    f"Landmarks - Visage {face['id']}",
                    display
                )

            if faces:
                cv2.waitKey(0)
                cv2.destroyAllWindows()

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Test terminé.")
