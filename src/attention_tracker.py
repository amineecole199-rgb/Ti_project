
import cv2
import mediapipe as mp
import threading
from pathlib import Path

try:
    from src.face_detector import MultiFaceDetector
    from src.head_pose_estimation import estimate_head_pose
    from src.gaze_tracking import estimate_gaze_direction
except ImportError:
    from face_detector import MultiFaceDetector
    from head_pose_estimation import estimate_head_pose
    from gaze_tracking import estimate_gaze_direction

class AttentionTracker:

    def __init__(self, confidence_threshold=0.85, num_faces=5):

        project_dir = Path(__file__).resolve().parents[1]
        model_path = project_dir / "models" / "face_landmarker.task"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle MediaPipe introuvable : {model_path}"
            )

        self.face_detector = MultiFaceDetector(
            confidence_threshold=confidence_threshold
        )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3
        )

        self.landmarker = (
            mp.tasks.vision.FaceLandmarker
            .create_from_options(options)
        )

    def analyze_frame(self, frame):

        results = []

        faces = self.face_detector.detect_faces(frame)

        for face in faces:

            crop = face["face_crop"]

            if crop is None or crop.size == 0:
                continue

            try:
                rgb_crop = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_crop
                )

                mp_result = self.landmarker.detect(mp_image)

                if not mp_result.face_landmarks:
                    continue

                landmarks = mp_result.face_landmarks[0]

                height, width = crop.shape[:2]

                pose = estimate_head_pose(
                    landmarks, width, height
                )

                gaze = estimate_gaze_direction(
                    landmarks, width, height
                )

                if pose is None:
                    continue

                gaze_center = (
                    f"{gaze['horizontal']}-{gaze['vertical']}"
                    if gaze is not None
                    else "Indéterminé"
                )

                face_result = {
                    "id": face["id"],
                    "bbox": face["bbox"],
                    "confidence": face["confidence"],
                    "face_crop": crop,
                    "yaw": pose["yaw"],
                    "pitch": pose["pitch"],
                    "roll": pose["roll"],
                    "gaze_center": gaze_center,
                    "gaze": gaze
                }

                results.append(face_result)

            except (cv2.error, ValueError, IndexError) as error:
                print(
                    f"Erreur d'analyse du visage {face['id']} : {error}"
                )

        return results

    def close(self):
        self.landmarker.close()


# ==================================================
# EXÉCUTION DIRECTE DE ATTENTION TRACKER
# ==================================================

def run_video_analysis():

    project_dir = Path(__file__).resolve().parents[1]
    video_path = project_dir / "data" / "cours_test.mp4"

    # 1. Ouvrir la vidéo
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la vidéo.")
        return

    # 2. Respecter le FPS original
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    delay = max(1, int(1000 / fps))

    # 3. Initialiser le tracker
    tracker = AttentionTracker(
        confidence_threshold=0.85,
        num_faces=5
    )

    print("Analyse vidéo démarrée...")

    lock = threading.Lock()

    state = {
        "busy": False,
        "results": [],
        "error": None
    }

    analysis_thread = None
    frame_count = 0

    # 4. Analyse en arrière-plan
    def analyze_async(frame_copy):

        try:
            new_results = tracker.analyze_frame(frame_copy)

            with lock:
                state["results"] = new_results

            print(
                f"\nDétection terminée : "
                f"{len(new_results)} visage(s)"
            )

        except Exception as error:

            with lock:
                state["error"] = str(error)

        finally:

            with lock:
                state["busy"] = False

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Fin de la vidéo.")
                break

            # 5. Analyser une image sur 15
            if frame_count % 15 == 0:

                with lock:
                    start_analysis = not state["busy"]

                    if start_analysis:
                        state["busy"] = True

                if start_analysis:

                    analysis_thread = threading.Thread(
                        target=analyze_async,
                        args=(frame.copy(),)
                    )

                    analysis_thread.start()

            # 6. Récupérer les dernières détections
            with lock:
                results = list(state["results"])
                error = state["error"]
                state["error"] = None

            if error:
                print("Erreur pendant l'analyse :", error)

            # 7. Dessiner les détections
            for face in results:

                x1, y1, x2, y2 = face["bbox"]

                yaw = face["yaw"]
                pitch = face["pitch"]
                roll = face["roll"]
                gaze = face["gaze_center"]

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = (
                    f"ID {face['id']} | "
                    f"Y:{yaw:.0f} P:{pitch:.0f} R:{roll:.0f}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Gaze: {gaze}",
                    (x1, max(40, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2
                )

            # 8. Afficher l'état
            with lock:
                processing = state["busy"]

            status = (
                "Analyse en cours..."
                if processing
                else "En attente"
            )

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # 9. Affichage identique au test
            display_frame = cv2.resize(
                frame,
                (960, 540)
            )

            cv2.imshow(
                "Test Attention Tracker",
                display_frame
            )

            key = cv2.waitKey(delay) & 0xFF

            if key == ord("q"):
                print("Arrêt demandé.")
                break

            frame_count += 1

    finally:

        if analysis_thread is not None:
            analysis_thread.join()

        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print("Test terminé.")


if __name__ == "__main__":
    run_video_analysis()
