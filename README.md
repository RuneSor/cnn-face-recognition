# Ansiktsgjenkjenning med CNN

Et konvolusjonelt nevralt nettverk (CNN) trent i PyTorch til å gjøre om et ansiktsbilde til en **embedding**, en vektor med 128 tall. Bilder av samme person havner nær hverandre, bilder av ulike personer havner langt fra hverandre. To ansikter sammenlignes ved å se på avstanden mellom embeddingene.

Modellen trenes med **batch-hard triplet loss** på [Labeled Faces in the Wild (LFW)](https://vis-www.cs.umass.edu/lfw/) og evalueres på personer den aldri har sett under treningen.

**[Prøv det her](https://runesor.github.io/cnn-face-recognition/)**: start kameraet, registrer deg med noen bilder, og la modellen kjenne deg igjen. Alt skjer i nettleseren, og ingen bilder sendes noe sted.

## Innhold

| Fil | Beskrivelse |
|---|---|
| `01_ansikt_embedding.ipynb` | Laster LFW, deler opp etter person, trener embedding-CNN med triplet loss, evaluerer (AUC, ROC) og viser embedding-rommet og nærmeste naboer |
| `face_embedder.pt` | Trente vekter med normalisering og terskel (lages av notatboken) |
| `docs/index.html` | Nettside som bruker kameraet til å registrere personer og kjenne dem igjen |
| `docs/face.js` | Felles pipeline: finn ansikt (MediaPipe), rett det opp mot LFW-malen, lag embedding (ONNX) |
| `docs/face_embedder.onnx` | Modellen med normalisering innebygd (lages av notatboken) |
| `docs/face_template.json` | Hvor øyne, nese og munn skal ligge i 62×47-bildet, og terskelen (lages av `tools/evaluer.py`) |
| `tools/` | Kalibrering av nettsiden mot LFW (se under) |

## Kjøre selv

Krever Python 3.10 eller nyere.

```bash
cd cnn-face-recognition
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Åpne `01_ansikt_embedding.ipynb` i VS Code, velg `.venv` som kernel og kjør cellene ovenfra og ned. LFW (~200 MB) lastes ned automatisk til `data/` første gang. Bruker Apple-GPU (MPS) hvis den er tilgjengelig.

## Nettsiden

Publisert med GitHub Pages fra `docs/` på https://runesor.github.io/cnn-face-recognition/. Kjøre lokalt:

```bash
python3 -m http.server 8123
```

Åpne http://localhost:8123/docs/. Kameraet krever `localhost` eller https. Alt kjører i nettleseren, og registrerte personer (små utsnitt og embeddings) lagres bare i nettleserens localStorage.

Siden finner ansiktet og 4 punkter (øyne, nesetipp, munn) med MediaPipe, roterer og skalerer bildet slik at punktene havner der de ligger i LFW-bildene modellen er trent på, og lager en embedding med ONNX Runtime Web. «Hvem er dette?» tar 3 bilder, tar snittet av embeddingene og sammenligner med alle lagrede bilder (høyeste cosinus-likhet per person).

### Kalibrering mot LFW

Malen og terskelen i `docs/face_template.json` er målt, ikke gjettet. Kjør på nytt etter at modellen er trent på nytt:

```bash
.venv/bin/python tools/lfw_liste.py                     # filsti og oppdeling for hvert LFW-bilde
python3 -m http.server 8123                             # i et eget vindu
mkdir -p /tmp/pw && (cd /tmp/pw && npm i playwright@1)
PLAYWRIGHT_DIR=/tmp/pw node tools/kalibrer.mjs          # kjører tools/kalibrer.html i Chrome
.venv/bin/python tools/evaluer.py                       # AUC, mal og terskel → docs/face_template.json
```

`kalibrer.html` finner snittposisjonen til punktene på treningspersonene og kjører hele nettleser-pipelinen på testpersonene. `evaluer.py` sammenligner med utsnittene notatboken bruker:

| | AUC | TAR@FAR1 % | Terskel |
|---|---|---|---|
| LFW-utsnitt (notatboken) | 0,949 | 0,474 | 0,358 |
| Nettleser-pipeline | 0,949 | 0,472 | 0,373 |

## Teknologi

- [PyTorch](https://pytorch.org/): modell og trening
- [scikit-learn](https://scikit-learn.org/): nedlasting av LFW, ROC/AUC og PCA
- [Matplotlib](https://matplotlib.org/): figurer
- [ONNX Runtime Web](https://onnxruntime.ai/) 1.31.1: modellen i nettleseren
- [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/web_js) (`@mediapipe/tasks-vision` 1.4.0): ansikt og punkter i nettleseren
