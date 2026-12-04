import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import csv
import cv2
from collections import defaultdict
from src.emotion_model import predict_emotion
from src.engagement_scorer import EngagementScorer
from src.plot_engagement import generate_engagement_plots
from src.attention_tracker import AttentionTracker


def run_pipeline(
    video_source="data/cours_test.mp4",
    output_csv_path="outputs/resultats_anonymes.csv",
    output_plot_path="outputs/courbe_engagement.png",
    num_faces=15,
    confidence_threshold=0.85,
):
    os.makedirs("outputs", exist_ok=True)

    tracker = AttentionTracker(
        confidence_threshold=confidence_threshold,
        num_faces=num_faces,
    )
    scorer = EngagementScorer()

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Erreur : Impossible d'ouvrir la vidéo '{video_source}'.")
        tracker.close()
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(fps)))  # Sous-échantillonnage : 1 image par seconde
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    window_name = "Analyse d'Engagement Etudiant - Temps Reel"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    frame_count = 0
    cached_annotations = []
    class_score = 0.0
    stats_par_seconde = defaultdict(list)

    print("Pipeline démarré (1 image/sec | Anonymisation stricte active).")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Fin de la vidéo atteinte.")
                break

            # Extraction et analyse d'exactement 1 image par seconde
            if frame_count % frame_interval == 0:
                faces_data = tracker.analyze_frame(frame)

                current_annotations = []
                student_results = []
                nb_concentres = nb_confus = nb_ennuyes = 0

                for face in faces_data:
                    x1, y1, x2, y2 = face["bbox"]
                    face_crop = face["face_crop"]

                    # Prédiction d'émotion
                    emotion, conf = predict_emotion(face_crop)

                    # ANONYMISATION STRICTE : destruction immédiate du visage recadré en RAM
                    del face_crop
                    face["face_crop"] = None

                    # Récupération Head Pose / Gaze
                    yaw = face.get("yaw", 0.0)
                    pitch = face.get("pitch", 0.0)
                    gaze_str = str(face.get("gaze_center", "Centre-Centre")).lower()

                    # Tolérance sur le regard vers l'écran (Centre-Centre, Centre-Haut, Centre-Bas)
                    gaze_centered = ("centre" in gaze_str) or ("center" in gaze_str)

                    eng = scorer.compute_student_engagement(yaw, pitch, gaze_centered, emotion, conf)
                    student_results.append(eng)

                    if eng["category"] == "concentre":
                        nb_concentres += 1
                    elif eng["category"] == "confus":
                        nb_confus += 1
                    else:
                        nb_ennuyes += 1

                    current_annotations.append({
                        "id": face["id"],
                        "bbox": (x1, y1, x2, y2),
                        "score": eng["score"],
                        "state": eng["state"],
                        "color": eng["color"],
                        "emotion": emotion,
                    })

                nb_etudiants = len(faces_data)
                del faces_data

                cached_annotations = current_annotations
                class_score = scorer.compute_class_engagement(student_results)

                seconde_t = int(frame_count // frame_interval)
                if nb_etudiants > 0:
                    pct_concentres = (nb_concentres / nb_etudiants) * 100.0
                    pct_confus = (nb_confus / nb_etudiants) * 100.0
                    pct_ennuyes = (nb_ennuyes / nb_etudiants) * 100.0
                else:
                    pct_concentres = pct_confus = pct_ennuyes = 0.0

                stats_par_seconde[seconde_t].append({
                    "nb": nb_etudiants,
                    "score": class_score,
                    "concentres": pct_concentres,
                    "confus": pct_confus,
                    "ennuyes": pct_ennuyes,
                })

            # Affichage temps réel (en mémoire uniquement, aucune image enregistrée sur disque)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 55), (25, 25, 25), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            global_color = (0, 220, 0) if class_score >= 70 else ((0, 165, 255) if class_score >= 50 else (0, 0, 230))
            header_text = f"Etudiants : {len(cached_annotations)}  |  Engagement Classe : {class_score}%"
            cv2.putText(frame, header_text, (20, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.85, global_color, 2)

            for ann in cached_annotations:
                x1, y1, x2, y2 = ann["bbox"]
                color = ann["color"]
                label = f"#{ann['id']} {ann['state']} ({ann['score']:.0f}%) - {ann['emotion']}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            cv2.imshow(window_name, frame)
            del frame

            frame_count += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                cv2.waitKey(-1)

    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    # Export du fichier CSV strictement anonyme
    with open(output_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Temps_t", "Nb_etudiants", "Score_moyen", "%_Concentres", "%_Confus", "%_Ennuyes"])

        for temps_t in sorted(stats_par_seconde.keys()):
            mesures = stats_par_seconde[temps_t]
            n = len(mesures)
            writer.writerow([
                temps_t,
                round(sum(m["nb"] for m in mesures) / n),
                round(sum(m["score"] for m in mesures) / n, 1),
                round(sum(m["concentres"] for m in mesures) / n, 1),
                round(sum(m["confus"] for m in mesures) / n, 1),
                round(sum(m["ennuyes"] for m in mesures) / n, 1),
            ])

    print(f"Rapport anonyme généré : {output_csv_path}")

    # Génération automatique du graphique d'engagement (lissage 10s)
    generate_engagement_plots(csv_path=output_csv_path, output_image_path=output_plot_path, window_seconds=10)


if __name__ == "__main__":
    scenarios = [
        {
            "nom": "Cours Présentiel",
            "video": "data/cours_en_presentiel.mp4",
            "csv": "outputs/resultats_presentiel.csv",
            "plot": "outputs/courbe_presentiel.png",
            "num_faces": 15,
            "confidence": 0.85,
        },
        {
            "nom": "Cours en Ligne",
            "video": "data/cours_en_ligne.mp4",
            "csv": "outputs/resultats_en_ligne.csv",
            "plot": "outputs/courbe_en_ligne.png",
            "num_faces": 30,
            "confidence": 0.70,
        },
        # Décommentez le bloc ci-dessous pour une démonstration en direct sur webcam :
         {
           "nom": "Démonstration Webcam",
          "video": 0,
          "csv": "outputs/resultats_webcam.csv",
          "plot": "outputs/courbe_webcam.png",
          "num_faces": 5,
          "confidence": 0.85,
         },
    ]

    for s in scenarios:
        print(f"\n{'='*50}")
        print(f"Lancement du scénario : {s['nom']}")
        print(f"{'='*50}")
        run_pipeline(
            video_source=s["video"],
            output_csv_path=s["csv"],
            output_plot_path=s["plot"],
            num_faces=s["num_faces"],
            confidence_threshold=s["confidence"],
        )