import cv2
import numpy as np


def estimate_head_pose(landmarks, image_width, image_height):
    """
    Estime l'orientation de la tête à partir des landmarks MediaPipe.
    Retourne yaw, pitch et roll en degrés, recentrés autour de 0°.
    """

    # Sélection de 6 landmarks importants
    landmark_ids = [1, 152, 33, 263, 61, 291]

    image_points = []

    for idx in landmark_ids:
        x = landmarks[idx].x * image_width
        y = landmarks[idx].y * image_height
        image_points.append([x, y])

    image_points = np.array(image_points, dtype=np.float64)

    # Points 3D du modèle de référence du visage
    model_points = np.array([
        [0.0, 0.0, 0.0],
        [0.0, -330.0, -65.0],
        [-225.0, 170.0, -135.0],
        [225.0, 170.0, -135.0],
        [-150.0, -150.0, -125.0],
        [150.0, -150.0, -125.0]
    ], dtype=np.float64)

    # Matrice de la caméra
    focal_length = image_width

    camera_matrix = np.array([
        [focal_length, 0, image_width / 2],
        [0, focal_length, image_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion_coefficients = np.zeros((4, 1))

    # Calcul de la pose de la tête
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion_coefficients,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    # Conversion du vecteur de rotation en matrice
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]

    # Correction du décalage de 180° dû au repère OpenCV
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180

    if roll > 90:
        roll -= 180
    elif roll < -90:
        roll += 180

    return {
        "yaw": float(yaw),
        "pitch": float(pitch),
        "roll": float(roll)
    }