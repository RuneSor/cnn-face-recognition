// Felles ansiktspipeline for nettsiden og kalibreringen:
// finn ansikt og 4 punkter (MediaPipe) → rett opp mot LFW-malen → 62×47-bilde → embedding (ONNX).
import { FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

export const W = 47;   // samme størrelse som LFW-bildene i notatboken
export const H = 62;

// MediaPipe-punkter: 0 høyre øye, 1 venstre øye, 2 nesetipp, 3 munn, 4–5 ørene.
// Ørene er ustabile når hodet vendes, så de brukes ikke.
export const KEYPOINTS = [0, 1, 2, 3];

const MP_WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const DETECTOR_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";

export async function createDetector(runningMode = "VIDEO") {
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  return FaceDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: DETECTOR_MODEL, delegate: "CPU" },
    runningMode,
    minDetectionConfidence: 0.5,
  });
}

export async function createEmbedder(url) {
  ort.env.wasm.numThreads = 1;   // unngår krav om cross-origin isolation
  return ort.InferenceSession.create(url);
}

// Største ansikt i resultatet, eller null
export function largestFace(result) {
  let best = null;
  for (const d of result.detections) {
    if (!d.boundingBox || d.keypoints.length < 4) continue;
    const area = d.boundingBox.width * d.boundingBox.height;
    if (!best || area > best.boundingBox.width * best.boundingBox.height) best = d;
  }
  return best;
}

// Punktene i piksler (MediaPipe gir dem som andel av bredde/høyde)
export function keypointsPx(det, width, height) {
  return KEYPOINTS.map(i => [det.keypoints[i].x * width, det.keypoints[i].y * height]);
}

// Minste kvadraters similaritetstransform (rotasjon, skalering, forskyvning) som
// flytter src-punktene så nær dst-punktene som mulig. Gir [a, b, tx, ty] der
// x' = a·x − b·y + tx og y' = b·x + a·y + ty.
export function fitSimilarity(src, dst) {
  const n = src.length;
  const mean = pts => pts.reduce(([sx, sy], [x, y]) => [sx + x / n, sy + y / n], [0, 0]);
  const [sx, sy] = mean(src);
  const [dx, dy] = mean(dst);
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i][0] - sx, py = src[i][1] - sy;
    const qx = dst[i][0] - dx, qy = dst[i][1] - dy;
    num1 += px * qx + py * qy;
    num2 += px * qy - py * qx;
    den += px * px + py * py;
  }
  const a = num1 / den, b = num2 / den;
  return [a, b, dx - (a * sx - b * sy), dy - (b * sx + a * sy)];
}

// Vi tegner først i 4× oppløsning og skalerer så ned, for å unngå hakkete kanter
const SUPERSAMPLE = 4;
let bigCanvas = null;

// Retter opp ansiktet i source (video, bilde eller canvas) og tegner det i out (W×H-canvas)
export function alignFace(source, pts, template, out) {
  const [a, b, tx, ty] = fitSimilarity(pts, template);
  if (!bigCanvas) {
    bigCanvas = document.createElement("canvas");
    bigCanvas.width = W * SUPERSAMPLE;
    bigCanvas.height = H * SUPERSAMPLE;
  }
  const s = SUPERSAMPLE;
  const big = bigCanvas.getContext("2d");
  big.setTransform(1, 0, 0, 1, 0, 0);
  big.fillStyle = "#808080";
  big.fillRect(0, 0, bigCanvas.width, bigCanvas.height);
  big.setTransform(a * s, b * s, -b * s, a * s, tx * s, ty * s);
  big.imageSmoothingQuality = "high";
  big.drawImage(source, 0, 0);

  out.width = W;
  out.height = H;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bigCanvas, 0, 0, W, H);
  return out;
}

// Embedding (128 tall, lengde 1) for et W×H-canvas med ferdig opprettet ansikt
export async function embed(session, canvas) {
  const { data } = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, W, H);
  const input = new Float32Array(3 * H * W);
  for (let i = 0; i < H * W; i++) {
    input[i] = data[4 * i] / 255;                 // R
    input[H * W + i] = data[4 * i + 1] / 255;     // G
    input[2 * H * W + i] = data[4 * i + 2] / 255; // B
  }
  const out = await session.run({ image: new ort.Tensor("float32", input, [1, 3, H, W]) });
  return Float32Array.from(out.embedding.data);
}

export function dot(u, v) {
  let s = 0;
  for (let i = 0; i < u.length; i++) s += u[i] * v[i];
  return s;
}

// Snitt av flere embeddings, normalisert til lengde 1
export function meanEmbedding(list) {
  const m = new Float32Array(list[0].length);
  for (const e of list) for (let i = 0; i < m.length; i++) m[i] += e[i];
  const len = Math.hypot(...m);
  return m.map(x => x / len);
}
