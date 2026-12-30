import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

LONGUEUR = 30        # images par sequence (comme a la collecte)
SEUIL = 0.60         # confiance minimale pour afficher un signe
LISSAGE = 0.7        # 0 = pas de lissage, proche de 1 = tres lisse

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class Modele(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 128, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


def extraire(results):
    """Une image -> 126 nombres (main gauche 63 + main droite 63)."""
    vecteur = np.zeros(126)
    if results.multi_hand_landmarks:
        paires = zip(results.multi_hand_landmarks, results.multi_handedness)
        for main, info in paires:
            pts = [[p.x, p.y, p.z] for p in main.landmark]
            coords = np.array(pts).flatten()
            if info.classification[0].label == "Left":
                vecteur[:63] = coords
            else:
                vecteur[63:] = coords
    return vecteur


def normaliser(X):
    """(N,30,126) -> meme forme, identique a train.py."""
    N, T, _ = X.shape
    m = X.reshape(N, T, 2, 21, 3).copy()
    poignet = m[:, :, :, 0, :].copy()
    rel = m - poignet[:, :, :, None, :]
    echelle = np.linalg.norm(rel[..., :2], axis=-1).max(axis=-1)
    echelle = np.where(echelle > 1e-6, echelle, 1.0)
    rel = rel / echelle[:, :, :, None, None]
    rel[:, :, :, 0, :] = poignet
    return rel.reshape(N, T, 126).astype(np.float32)


def texte(frame, msg, pos, couleur, taille=0.8):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX,
                taille, couleur, 2)


def main():
    sauvegarde = torch.load("modele.pt")
    signes = sauvegarde["signes"]
    modele = Modele(len(signes))
    modele.load_state_dict(sauvegarde["state"])
    modele.eval()
    print("Signes :", signes)
    print("Appuie sur q dans la fenetre video pour quitter.")

    cap = cv2.VideoCapture(0)
    tampon = []                         # les dernieres images (126 nombres)
    mains_vues = []                     # 1 si une main vue sur cette image
    lisse = np.zeros(len(signes))

    with mp_hands.Hands(max_num_hands=2,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                for main in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, main,
                                           mp_hands.HAND_CONNECTIONS)

            tampon.append(extraire(results))
            mains_vues.append(1 if results.multi_hand_landmarks else 0)
            tampon = tampon[-LONGUEUR:]
            mains_vues = mains_vues[-LONGUEUR:]

            if len(tampon) < LONGUEUR:
                texte(frame, "Chargement...", (10, 30), (0, 165, 255))
            elif sum(mains_vues) < LONGUEUR // 2:
                lisse = np.zeros(len(signes))
                texte(frame, "Montre ta main", (10, 30), (200, 200, 200))
            else:
                x = normaliser(np.array([tampon], dtype=np.float32))
                with torch.no_grad():
                    sortie = modele(torch.tensor(x))
                    probas = torch.softmax(sortie, dim=1)[0].numpy()
                lisse = LISSAGE * lisse + (1 - LISSAGE) * probas
                k = int(lisse.argmax())
                if lisse[k] >= SEUIL:
                    msg = signes[k] + "  " + str(int(lisse[k] * 100)) + "%"
                    texte(frame, msg, (10, 30), (0, 200, 0), 1.0)
                else:
                    texte(frame, "...", (10, 30), (200, 200, 200), 1.0)

            cv2.imshow("Reconnaissance", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()