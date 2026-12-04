
import numpy as np


def estimate_gaze_direction(landmarks, image_width, image_height):
    """
    Estime approximativement la direction du regard
    à partir des landmarks des yeux et des iris MediaPipe.

    Retourne :
        direction horizontale, direction verticale
    """

    # Indices des landmarks des iris
    LEFT_IRIS = [468, 469, 470, 471, 472]
    RIGHT_IRIS = [473, 474, 475, 476, 477]

    # Points de référence des yeux
    LEFT_EYE = [33, 133]
    RIGHT_EYE = [362, 263]

    # Récupérer les coordonnées d'un point
    def get_point(index):
        return np.array([
            landmarks[index].x * image_width,
            landmarks[index].y * image_height
        ])

    # Centre de l'iris
    left_iris = np.mean(
        [get_point(i) for i in LEFT_IRIS], axis=0
    )

    right_iris = np.mean(
        [get_point(i) for i in RIGHT_IRIS], axis=0
    )

    # Centre horizontal des yeux
    left_eye_center = np.mean(
        [get_point(i) for i in LEFT_EYE], axis=0
    )

    right_eye_center = np.mean(
        [get_point(i) for i in RIGHT_EYE], axis=0
    )

    # Normaliser la position horizontale de l'iris
    left_width = abs(get_point(133)[0] - get_point(33)[0])
    right_width = abs(get_point(263)[0] - get_point(362)[0])

    if left_width < 1 or right_width < 1:
        return None

    left_ratio = (
        left_iris[0] - get_point(33)[0]
    ) / left_width

    right_ratio = (
        right_iris[0] - get_point(362)[0]
    ) / right_width

    horizontal_ratio = (left_ratio + right_ratio) / 2

    # Estimation horizontale
    if horizontal_ratio < 0.40:
        horizontal = "Gauche"
    elif horizontal_ratio > 0.60:
        horizontal = "Droite"
    else:
        horizontal = "Centre"

    # Position verticale des iris par rapport aux yeux
    left_top = get_point(159)[1]
    left_bottom = get_point(145)[1]

    right_top = get_point(386)[1]
    right_bottom = get_point(374)[1]

    left_eye_height = left_bottom - left_top
    right_eye_height = right_bottom - right_top

    if left_eye_height < 1 or right_eye_height < 1:
        return None

    left_vertical = (
        left_iris[1] - left_top
    ) / left_eye_height

    right_vertical = (
        right_iris[1] - right_top
    ) / right_eye_height

    vertical_ratio = (left_vertical + right_vertical) / 2

    if vertical_ratio < 0.35:
        vertical = "Haut"
    elif vertical_ratio > 0.65:
        vertical = "Bas"
    else:
        vertical = "Centre"

    return {
        "horizontal": horizontal,
        "vertical": vertical,
        "horizontal_ratio": float(horizontal_ratio),
        "vertical_ratio": float(vertical_ratio)
    }
