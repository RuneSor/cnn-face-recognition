# Ansiktsgjenkjenning med CNN

Et konvolusjonelt nevralt nettverk (CNN) trent i PyTorch til å gjøre om et ansiktsbilde til en **embedding**, en vektor med 128 tall. Bilder av samme person havner nær hverandre, bilder av ulike personer havner langt fra hverandre. To ansikter sammenlignes ved å se på avstanden mellom embeddingene.

Modellen trenes med **batch-hard triplet loss** på [Labeled Faces in the Wild (LFW)](https://vis-www.cs.umass.edu/lfw/) og evalueres på personer den aldri har sett under treningen.

## Innhold

| Fil | Beskrivelse |
|---|---|
| `01_ansikt_embedding.ipynb` | Laster LFW, deler opp etter person, trener embedding-CNN med triplet loss, evaluerer (AUC, ROC) og viser embedding-rommet og nærmeste naboer |
| `face_embedder.pt` | Trente vekter med normalisering og terskel (lages av notatboken) |

## Kjøre selv

Krever Python 3.10 eller nyere.

```bash
cd cnn-face-recognition
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Åpne `01_ansikt_embedding.ipynb` i VS Code, velg `.venv` som kernel og kjør cellene ovenfra og ned. LFW (~200 MB) lastes ned automatisk til `data/` første gang. Bruker Apple-GPU (MPS) hvis den er tilgjengelig.

## Teknologi

- [PyTorch](https://pytorch.org/): modell og trening
- [scikit-learn](https://scikit-learn.org/): nedlasting av LFW, ROC/AUC og PCA
- [Matplotlib](https://matplotlib.org/): figurer
