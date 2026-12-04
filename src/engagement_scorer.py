class EngagementScorer:
    def __init__(self):
        """
        Matrice de décision :
        - Concentré : 100 %
        - Confus (Alerte pédagogique) : 50 %
        - Ennuyé / Distrait : 10 %
        """
        pass

    def compute_student_engagement(self, yaw: float, pitch: float, gaze_center: bool, emotion: str, confidence: float = 1.0) -> dict:
        emotion = emotion.lower()

        # 1. Ennuyé / Distrait (10 %) : tête baissée (Pitch < -20°), tournée (|Yaw| > 25°), regard fuyant ou émotion Tristesse
        if pitch < -20.0 or abs(yaw) > 25.0 or not gaze_center or emotion in ("sad", "disgust"):
            return {
                "score": 10.0,
                "state": "Ennuye / Distrait",
                "category": "ennuye",
                "color": (0, 0, 230),      # Rouge
                "emotion": emotion
            }

        # 2. Confus (50 % — Alerte pédagogique) : Peur, Surprise ou Colère + tête orientée vers le cours
        if emotion in ("fear", "surprise", "angry"):
            return {
                "score": 50.0,
                "state": "Confus (Alerte)",
                "category": "confus",
                "color": (0, 140, 255),    # Orange
                "emotion": emotion
            }

        # 3. Concentré (100 %) : Neutre ou Joie + tête face au cours (|Yaw| < 20° et |Pitch| < 20°) + Regard centré
        if emotion in ("neutral", "happy") and abs(yaw) < 20.0 and abs(pitch) < 20.0 and gaze_center:
            return {
                "score": 100.0,
                "state": "Concentre",
                "category": "concentre",
                "color": (0, 200, 0),      # Vert
                "emotion": emotion
            }

        # Cas intermédiaire (ex: |Yaw| entre 20° et 25° ou Pitch >= 20° avec émotion neutre/joie)
        return {
            "score": 50.0,
            "state": "Confus (Alerte)",
            "category": "confus",
            "color": (0, 140, 255),
            "emotion": emotion
        }

    def compute_class_engagement(self, student_results: list) -> float:
        """Calcule le Score_moyen de toute la classe sur la frame."""
        if not student_results:
            return 0.0
        return round(sum(res["score"] for res in student_results) / len(student_results), 1)