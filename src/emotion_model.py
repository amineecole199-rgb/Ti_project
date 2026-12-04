import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import timm

class EmotionClassifier:
    def __init__(self, model_path="models/best_cnn_fer2013.pth", model_type="cnn"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # L'ordre alphabétique exact généré par ImageFolder sur FER2013
        self.classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        self.model_type = model_type

        # 1. Construction de l'architecture vide
        if model_type == "cnn":
            self.model = models.resnet18(weights=None)
            self.model.fc = nn.Linear(self.model.fc.in_features, len(self.classes))
        elif model_type == "vit":
            self.model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(self.classes))
        else:
            raise ValueError("model_type doit être 'cnn' ou 'vit'")

        # 2. Chargement des poids entraînés sur Colab
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # 3. Transformations identiques à celles du jeu de test
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, face_bgr):
        """
        Prend une image de visage recadrée par OpenCV (format BGR),
        et retourne l'émotion prédite (str) ainsi que la probabilité (float).
        """
        if face_bgr is None or face_bgr.size == 0:
            return "neutral", 0.0

        # Conversion BGR (OpenCV) -> RGB (PIL)
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(face_rgb)

        # Prétraitement et ajout de la dimension batch [1, 3, 224, 224]
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

        emotion = self.classes[predicted_idx.item()]
        return emotion, confidence.item()

# Petit bloc de test rapide si vous exécutez ce fichier directement
_default_classifier = None

def predict_emotion(face_bgr):
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = EmotionClassifier(model_path="models/best_cnn_fer2013.pth", model_type="cnn")
    return _default_classifier.predict(face_bgr)
if __name__ == "__main__":
    classifier = EmotionClassifier(model_path="models/best_cnn_fer2013.pth", model_type="cnn")
    print("Modèle chargé avec succès sur :", classifier.device)