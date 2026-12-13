"""Lager tools/lfw_liste.json: filsti, person-id og trening/test for hvert LFW-bilde,
i samme rekkefølge og med samme oppdeling som i 01_ansikt_embedding.ipynb.

Kjøres fra prosjektmappen:  .venv/bin/python tools/lfw_liste.py
"""
import json
import os

import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.datasets._lfw import _load_imgs

ROOT = "data/lfw_home/lfw_funneled"
SEED = 0

# Samme skanning som sklearn sin _fetch_lfw_people (min_faces_per_person=2)
names, paths = [], []
for person in sorted(os.listdir(ROOT)):
    folder = os.path.join(ROOT, person)
    if not os.path.isdir(folder):
        continue
    files = [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
    if len(files) >= 2:
        names += [person.replace("_", " ")] * len(files)
        paths += files
target = np.searchsorted(np.unique(names), names)
order = np.arange(len(paths))
np.random.RandomState(42).shuffle(order)
paths = [paths[i] for i in order]
target = target[order]

# Sjekk at vi har fått nøyaktig samme bilder og rekkefølge som notatboken
lfw = fetch_lfw_people(data_home="data", min_faces_per_person=2, color=True, resize=0.5)
assert (target == lfw.target).all(), "person-id-ene stemmer ikke"
check = _load_imgs(paths[:20], (slice(70, 195), slice(78, 172)), True, 0.5)
assert np.allclose(check, lfw.images[:20]), "bildene stemmer ikke"

# Samme oppdeling etter person som i notatboken
persons = np.unique(target)
rng = np.random.default_rng(SEED)
rng.shuffle(persons)
test_persons = set(persons[: int(0.2 * len(persons))].tolist())

rows = [{"path": p, "label": int(t), "split": "test" if t in test_persons else "train"}
        for p, t in zip(paths, target)]
with open("tools/lfw_liste.json", "w") as f:
    json.dump(rows, f)
print(f"{len(rows)} bilder, {sum(r['split'] == 'test' for r in rows)} i test → tools/lfw_liste.json")
