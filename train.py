import os, glob
import numpy as np
import torch
import torch.nn as nn

DOSSIER = "data"
EPOCHS = 60
torch.manual_seed(42)

# 1) Chargement : un dossier = une classe
signes = sorted(os.listdir(DOSSIER))
X, y = [], []
for i, signe in enumerate(signes):
    for f in glob.glob(f"{DOSSIER}/{signe}/*.npy"):
        X.append(np.load(f))
        y.append(i)
X = np.array(X, dtype=np.float32)   # (240, 30, 126)
y = np.array(y)
print("Donnees :", X.shape, "| classes :", signes)

# 2) Entrainement / test (80 / 20, meme proportion de chaque signe)
rng = np.random.default_rng(42)
idx_tr, idx_te = [], []
for c in range(len(signes)):
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    n_te = int(round(len(idx) * 0.2))
    idx_te += list(idx[:n_te])
    idx_tr += list(idx[n_te:])
X_tr, X_te = torch.tensor(X[idx_tr]), torch.tensor(X[idx_te])
y_tr, y_te = torch.tensor(y[idx_tr]), torch.tensor(y[idx_te])

# 3) Modele : LSTM -> couche de classification
class Modele(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 64, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))

modele = Modele(len(signes))
opt = torch.optim.Adam(modele.parameters(), lr=1e-3)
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
        xb = X_tr[idx] + 0.005 * torch.randn_like(X_tr[idx])  # petit bruit
        opt.zero_grad()
        perte(modele(xb), y_tr[idx].long()).backward()
        opt.step()
    if epoch % 10 == 0:
        acc_tr, _ = precision(X_tr, y_tr)
        acc_te, _ = precision(X_te, y_te)
        print(f"Epoch {epoch:3d} | train {acc_tr:.2f} | test {acc_te:.2f}")

# 5) Resultats et sauvegarde
acc_te, pred = precision(X_te, y_te)
print(f"\nPrecision finale sur le test : {acc_te:.2%}")
print("Classes :", signes)
cm = np.zeros((len(signes), len(signes)), dtype=int)
for vrai, p in zip(y_te.numpy(), pred.numpy()):
    cm[vrai, p] += 1
print(cm)

torch.save({"state": modele.state_dict(), "signes": signes}, "modele.pt")
print("Modele sauvegarde : modele.pt")