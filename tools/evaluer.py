"""Sammenligner nettleser-pipelinen (MediaPipe + oppretting) med utsnittene modellen er trent på,
og lagrer malen og terskelen til nettsiden i docs/face_template.json.

Kjøres etter tools/kalibrer.mjs:  .venv/bin/python tools/evaluer.py
"""
import base64
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import roc_auc_score, roc_curve


def scores(emb, y):
    sim = emb @ emb.T
    iu = np.triu_indices(len(y), k=1)
    s = sim[iu]
    same = (y[:, None] == y[None, :])[iu]
    fpr, tpr, thr = roc_curve(same, s)
    bal = (tpr + 1 - fpr) / 2
    best = bal.argmax()
    return {
        "auc": roc_auc_score(same, s),
        "bal_acc": bal[best],
        "terskel": float(thr[best]),
        "tar@far1%": tpr[np.searchsorted(fpr, 0.01, side="right") - 1],
        "sim_samme": s[same].mean(),
        "sim_ulik": s[~same].mean(),
    }


def show(name, r):
    print(f"{name:<26} AUC {r['auc']:.3f}   bal. nøyaktighet {r['bal_acc']:.3f}   TAR@FAR1% {r['tar@far1%']:.3f}"
          f"   likhet samme/ulik {r['sim_samme']:.2f}/{r['sim_ulik']:.2f}   terskel {r['terskel']:.3f}")


res = json.load(open("tools/kalibrering.json"))
idx = np.array(res["testIndex"])
y = np.array(res["labels"])
ok = np.array([e is not None for e in res["embeddings"]])
print(f"Mal fra {res['trainUsed']} treningsbilder ({res['trainMissed']} uten ansikt)")
print(f"Testbilder uten ansikt: {(~ok).sum()} av {len(ok)}\n")

# Referanse: samme ONNX-modell på utsnittene fra fetch_lfw_people (det notatboken måler)
lfw = fetch_lfw_people(data_home="data", min_faces_per_person=2, color=True, resize=0.5)
X = lfw.images.astype(np.float32)
if X.max() > 1:
    X /= 255.0
sess = ort.InferenceSession("docs/face_embedder.onnx")
ref = np.concatenate([sess.run(None, {"image": X[i:i + 1].transpose(0, 3, 1, 2)})[0] for i in idx])

browser = np.array([e for e in res["embeddings"] if e is not None], dtype=np.float32)
r_ref = scores(ref[ok], y[ok])
r_browser = scores(browser, y[ok])
show("LFW-utsnitt (notatboken)", r_ref)
show("Nettleser-pipeline", r_browser)

# Samme bilde, to utsnitt: er de like?
cos = (ref[ok] * browser).sum(1)
print(f"\nCosinus-likhet mellom de to utsnittene av samme bilde: median {np.median(cos):.2f}")

template = {
    "points": [[round(x, 2), round(v, 2)] for x, v in res["template"]],
    "threshold": round(r_browser["terskel"], 3),
    "note": "Punktene (høyre øye, venstre øye, nesetipp, munn) i 47×62-bildet. Lages av tools/evaluer.py.",
}
json.dump(template, open("docs/face_template.json", "w"), ensure_ascii=False, indent=2)
print("\nLagret docs/face_template.json:", template["points"], "terskel", template["threshold"])

# Figur: LFW-utsnitt over, nettleserens utsnitt under
samples = res["samples"][:10]
fig, axes = plt.subplots(2, len(samples), figsize=(1.3 * len(samples), 3.6))
for col, s in enumerate(samples):
    axes[0, col].imshow(X[s["i"]])
    png = base64.b64decode(s["png"].split(",")[1])
    axes[1, col].imshow(Image.open(io.BytesIO(png)))
    for ax in axes[:, col]:
        ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_ylabel("LFW")
axes[1, 0].set_ylabel("Nettleser")
plt.tight_layout()
plt.savefig("tools/sammenligning.png", dpi=110)
print("Lagret tools/sammenligning.png")
