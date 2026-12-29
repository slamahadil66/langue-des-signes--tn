import os
import glob
import numpy as np
import torch
import torch.nn as nn

DOSSIER = "data"
EPOCHS = 70
torch.manual_seed(42)


def normaliser(X):
    """(N,30,126) -> meme forme, mains relatives au poignet, taille constante."""
    N, T, _ = X.shape
    m = X.reshape(N, T, 2, 21, 3).copy()
    poignet = m[:, :, :, 0, :].copy()
    rel = m - poignet[:, :, :, None, :]
    echelle = np.linalg.norm(rel[..., :2], axis=-1).max(axis=-1)
    echelle = np.where(echelle > 1e-6, echelle, 1.0)
    rel = rel / echelle[:, :, :, None, None]
    rel[:, :, :, 0, :] = poignet
    return rel.reshape(N, T, 126).astype(np.float32)


# 1) Chargement : un dossier = une classe
signes = sorted(os.listdir(DOSSIER))
X = []
y = []
for i, signe in enumerate(signes):
    motif = os.path.join(DOSSIER, signe, "*.npy")
    for f in glob.glob(motif):
        X.append(np.load(f))
        y.append(i)
X = normaliser(np.array(X, dtype=np.float32))
y = np.array(y)
print("Donnees :", X.shape, "| classes :", signes)

# 2) Entrainement / test (80 / 20, meme proportion de chaque signe)
rng = np.random.default_rng(42)
idx_tr = []
idx_te = []
for c in range(len(signes)):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    n_te = int(round(len(idx) * 0.2))
    idx_te += list(idx[:n_te])
    idx_tr += list(idx[n_te:])
X_tr = torch.tensor(X[idx_tr])
X_te = torch.tensor(X[idx_te])
y_tr = torch.tensor(y[idx_tr]).long()
y_te = torch.tensor(y[idx_te]).long()


# 3) Modele
class Modele(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 128, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


modele = Modele(len(signes))
opt = torch.optim.Adam(modele.parameters(), lr=3e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
perte = nn.CrossEntropyLoss()


def precision(X, y):
    modele.eval()
    with torch.no_grad():
        pred = modele(X).argmax(dim=1)
    return (pred == y).float().mean().item(), pred


# 4) Boucle d'entrainement
for epoch in range(1, EPOCHS + 1):
    modele.train()
    ordre = torch.randperm(len(X_tr))
    for i in range(0, len(X_tr), 16):
        idx = ordre[i:i + 16]
        xb = X_tr[idx] + 0.01 * torch.randn_like(X_tr[idx])
        opt.zero_grad()
        perte(modele(xb), y_tr[idx]).backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
    sched.step()
    if epoch % 10 == 0:
        acc_tr, _ = precision(X_tr, y_tr)
        acc_te, _ = precision(X_te, y_te)
        print("Epoch", epoch, "| train", round(acc_tr, 2),
              "| test", round(acc_te, 2))

# 5) Resultats et sauvegarde
acc_te, pred = precision(X_te, y_te)
print()
print("Precision finale sur le test :", round(acc_te * 100, 1), "%")
print("Classes :", signes)
cm = np.zeros((len(signes), len(signes)), dtype=int)
for vrai, p in zip(y_te.numpy(), pred.numpy()):
    cm[vrai, p] += 1
print(cm)

torch.save({"state": modele.state_dict(), "signes": signes}, "modele.pt")
print("Modele sauvegarde : modele.pt")