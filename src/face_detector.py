import cv2
from retinaface import RetinaFace

class MultiFaceDetector:
    def __init__(self, confidence_threshold=0.90, margin_ratio=0.15):
        """
        Détecteur multi-visages basé sur RetinaFace.
        :param confidence_threshold: Seuil minimum de certitude pour valider un visage (0.0 à 1.0)
        :param margin_ratio: Marge ajoutée autour du visage (15% par défaut) pour ne pas couper le menton ou le front
        """
        self.confidence_threshold = confidence_threshold
        self.margin_ratio = margin_ratio

    def detect_faces(self, frame_bgr):
        """
        Détecte tous les visages dans une image BGR.
        Retourne une liste de dictionnaires :
        [
            {
                "id": int,
                "bbox": (x1, y1, x2, y2),
                "confidence": float,
                "face_crop": image BGR recadrée
            },
            ...
        ]
        """
        h, w, _ = frame_bgr.shape
        detected_faces = []

        # RetinaFace retourne un dictionnaire {'face_1': {...}, 'face_2': {...}} ou un tuple vide si aucun visage
        resp = RetinaFace.detect_faces(frame_bgr, threshold=self.confidence_threshold)

        if not isinstance(resp, dict):
            return detected_faces

        for idx, (face_key, face_info) in enumerate(resp.items(), start=1):
            score = float(face_info["score"])
            x_min, y_min, x_max, y_max = face_info["facial_area"]

            # Ajout d'une marge proportionnelle autour du visage
            box_w = x_max - x_min
            box_h = y_max - y_min
            margin_x = int(box_w * self.margin_ratio)
            margin_y = int(box_h * self.margin_ratio)

            x1 = max(0, x_min - margin_x)
            y1 = max(0, y_min - margin_y)
            x2 = min(w, x_max + margin_x)
            y2 = min(h, y_max + margin_y)

            face_crop = frame_bgr[y1:y2, x1:x2]

            # Ignorer les découpes invalides (trop petites ou vides)
            if face_crop.size == 0:
                continue

            detected_faces.append({
                "id": idx,
                "bbox": (x1, y1, x2, y2),
                "confidence": round(score, 3),
                "face_crop": face_crop
            })

        return detected_faces


# Bloc de test en direct (appuyez sur 'q' pour quitter)
if __name__ == "__main__":
    detector = MultiFaceDetector(confidence_threshold=0.85)
    
    # Mettre le chemin d'une vidéo enregistrée (ou 0 pour la webcam)
    video_source = "data/8198517-hd_1920_1080_25fps.mp4" 
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Erreur : Impossible d'ouvrir la source vidéo '{video_source}'.")
    else:
        print("Analyse vidéo lancée. Appuyez sur 'q' pour quitter, 'p' pour mettre en pause.")
        frame_count = 0
        faces = []
    window_name = "Test RetinaFace - Video de Cours"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while True:
            ret, frame = cap.read()
            if not ret:
                print("Fin de la vidéo.")
                break

            # Optimisation CPU : RetinaFace est lourd, on analyse 1 image sur 5
            if frame_count % 5 == 0:
                faces = detector.detect_faces(frame)
            frame_count += 1

            cv2.putText(frame, f"Etudiants detectes : {len(faces)}", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

            for face in faces:
                x1, y1, x2, y2 = face["bbox"]
                label = f"Etudiant #{face['id']} ({face['confidence']*100:.0f}%)"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(25) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                cv2.waitKey(-1) # Pause jusqu'à une nouvelle touche

    cap.release()
    cv2.destroyAllWindows()