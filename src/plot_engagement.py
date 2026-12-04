import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def generate_engagement_plots(
    csv_path="outputs/resultats_anonymes.csv",
    output_image_path="outputs/courbe_engagement.png",
    window_seconds=10,
):
    if not os.path.exists(csv_path):
        print(f"Erreur : Fichier '{csv_path}' introuvable.")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("Aucune donnée dans le CSV pour tracer les graphiques.")
        return

    # 1. Lissage par moyenne glissante (fenêtre de 10 à 15 secondes, min_periods=1 pour le début de vidéo)
    df["Score_lisse"] = df["Score_moyen"].rolling(window=window_seconds, min_periods=1).mean()
    df["Concentres_lisse"] = df["%_Concentres"].rolling(window=window_seconds, min_periods=1).mean()
    df["Confus_lisse"] = df["%_Confus"].rolling(window=window_seconds, min_periods=1).mean()
    df["Ennuyes_lisse"] = df["%_Ennuyes"].rolling(window=window_seconds, min_periods=1).mean()

    # Configuration du style Seaborn
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # --- Graphique 1 : Courbe d'engagement global de la classe ---
    ax1.plot(
        df["Temps_t"],
        df["Score_moyen"],
        color="#95a5a6",
        alpha=0.45,
        linestyle="--",
        label="Score brut (par seconde)",
    )
    ax1.plot(
        df["Temps_t"],
        df["Score_lisse"],
        color="#2ecc71",
        linewidth=2.8,
        label=f"Engagement lissé (moyenne glissante {window_seconds}s)",
    )
    ax1.axhline(70, color="#27ae60", linestyle=":", alpha=0.7, label="Seuil bon engagement (70%)")
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Score d'engagement (%)")
    ax1.set_title("Évolution de l'Engagement Global de la Classe", fontsize=13, fontweight="bold")
    ax1.legend(loc="lower right")

    # --- Graphique 2 : Évolution des états émotionnels / pédagogiques ---
    ax2.plot(df["Temps_t"], df["Concentres_lisse"], color="#2ecc71", linewidth=2.3, label="% Concentrés")
    ax2.plot(df["Temps_t"], df["Confus_lisse"], color="#f39c12", linewidth=2.3, label="% Confus / Distraits")
    ax2.plot(df["Temps_t"], df["Ennuyes_lisse"], color="#e74c3c", linewidth=2.3, label="% Ennuyés / Désengagés")

    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Temps de la séance (secondes)")
    ax2.set_ylabel("Proportion de la classe (%)")
    ax2.set_title(f"Évolution des États des Étudiants (Lissage {window_seconds}s)", fontsize=13, fontweight="bold")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    plt.savefig(output_image_path, dpi=300)
    plt.close()

    print(f"Graphique d'engagement généré automatiquement : {output_image_path}")


if __name__ == "__main__":
    generate_engagement_plots()