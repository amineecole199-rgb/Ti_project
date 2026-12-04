class EngagementScorer:
    def __init__(self, yaw_threshold=20.0, pitch_min=-25.0, pitch_max=20.0):
        """
        Calcule le score d'engagement d'un étudiant (0 à 100%) en fusionnant
        les signaux d'attention (MediaPipe) et l'émotion prédite (CNN).
        """
        self.yaw_threshold = yaw_threshold
        self.pitch_min = pitch_min
        self.pitch_max = pitch_max

        # Pondération pédagogique des 7 émotions FER2013 (sur 1.0)
        self.emotion_weights = {
            "neutral": 0.90,   # Concentration calme (état normal en cours)
            "happy": 1.00,     # Enthousiasme / intérêt actif
            "surprise": 0.80,  # Réaction / curiosité
            "fear": 0.45,      # Incompréhension / stress
            "sad": 0.35,       # Ennui / fatigue
            "angry": 0.30,     # Frustration
            "disgust": 0.25    # Rejet / désintérêt
        }

    def _compute_head_pose_score(self, yaw: float, pitch: float) -> float:
        """Évalue l'orientation de la tête entre 0.0 et 1.0."""
        # Score horizontal (gauche/droite)
        yaw_abs = abs(yaw)
        if yaw_abs <= self.yaw_threshold:
            yaw_score = 1.0
        elif yaw_abs >= 45.0:
            yaw_score = 0.0
        else:
            yaw_score = 1.0 - (yaw_abs - self.yaw_threshold) / (45.0 - self.yaw_threshold)

        # Score vertical (haut/bas)
        if self.pitch_min <= pitch <= self.pitch_max:
            pitch_score = 1.0
        elif pitch < -35.0 or pitch > 35.0:
            pitch_score = 0.0
        elif pitch < self.pitch_min:
            pitch_score = 1.0 - (self.pitch_min - pitch) / (-self.pitch_min + 35.0)
        else:
            pitch_score = 1.0 - (pitch - self.pitch_max) / (35.0 - self.pitch_max)

        return (yaw_score + pitch_score) / 2.0

    def compute_student_engagement(self, yaw: float, pitch: float, gaze_center: bool, emotion: str, confidence: float = 1.0) -> dict:
        """
        Fusionne Head Pose, Gaze et Émotion pour retourner le score et l'état d'un étudiant.
        """
        # 1. Composante Attention physique (60% du total : 35% tête + 25% regard)
        head_score = self._compute_head_pose_score(yaw, pitch)
        gaze_score = 1.0 if gaze_center else 0.15
        attention_part = (0.35 * head_score) + (0.25 * gaze_score)

        # 2. Composante Émotionnelle (40% du total, pondérée par la confiance du CNN)
        raw_emotion_score = self.emotion_weights.get(emotion.lower(), 0.5)
        # Si le CNN est peu sûr (< 0.5), on rapproche doucement vers un score neutre (0.7)
        adjusted_emotion = (confidence * raw_emotion_score) + ((1.0 - confidence) * 0.70)
        emotion_part = 0.40 * adjusted_emotion

        # 3. Score global en pourcentage (0 - 100)
        total_score = round((attention_part + emotion_part) * 100.0, 1)

        # 4. Détermination de l'état et de la couleur BGR (pour OpenCV)
        if not gaze_center and abs(yaw) > self.yaw_threshold:
            state = "Distrait"
            color = (0, 140, 255)      # Orange
        elif total_score >= 75.0:
            state = "Tres engage"
            color = (0, 200, 0)        # Vert vif
        elif total_score >= 55.0:
            state = "Attentif"
            color = (0, 220, 180)      # Vert-jaune
        elif total_score >= 40.0:
            state = "Distrait"
            color = (0, 140, 255)      # Orange
        else:
            state = "Desengage"
            color = (0, 0, 230)        # Rouge

        return {
            "score": total_score,
            "state": state,
            "color": color,
            "emotion": emotion
        }

    def compute_class_engagement(self, student_results: list) -> float:
        """Calcule la moyenne d'engagement de toute la classe sur une frame."""
        if not student_results:
            return 0.0
        scores = [res["score"] for res in student_results]
        return round(sum(scores) / len(scores), 1)


# Test unitaire indépendant (sans attendre le fichier de votre camarade)
if __name__ == "__main__":
    scorer = EngagementScorer()

    cas_tests = [
        {"nom": "Etudiant 1 (Regarde tableau + neutre)", "yaw": 5.0, "pitch": -2.0, "gaze": True, "emotion": "neutral", "conf": 0.85},
        {"nom": "Etudiant 2 (Tourne la tete)", "yaw": 32.0, "pitch": 4.0, "gaze": False, "emotion": "happy", "conf": 0.78},
        {"nom": "Etudiant 3 (Baisse la tete / fatigue)", "yaw": -8.0, "pitch": -28.0, "gaze": False, "emotion": "sad", "conf": 0.70},
    ]

    resultats = []
    for c in cas_tests:
        res = scorer.compute_student_engagement(c["yaw"], c["pitch"], c["gaze"], c["emotion"], c["conf"])
        resultats.append(res)
        print(f"{c['nom']} -> Score: {res['score']}% | Etat: {res['state']}")

    print(f"\nEngagement global de la classe : {scorer.compute_class_engagement(resultats)}%")