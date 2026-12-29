// Copies the MediaPipe vision WASM runtime into public/ and downloads the hand
// landmark model next to it, so the game (and the desktop app) runs offline.
import { cpSync, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const from = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const to = join(root, 'public', 'mediapipe', 'wasm');
mkdirSync(to, { recursive: true });
cpSync(from, to, { recursive: true });
console.log('MediaPipe WASM copied to public/mediapipe/wasm');

const model = join(root, 'public', 'mediapipe', 'hand_landmarker.task');
if (existsSync(model) && statSync(model).size > 1_000_000) {
  console.log('Hand model already in public/mediapipe');
} else {
  try {
    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    writeFileSync(model, Buffer.from(await res.arrayBuffer()));
    console.log('Hand model downloaded to public/mediapipe/hand_landmarker.task');
  } catch (e) {
    // Not fatal: the game falls back to loading the model online.
    console.warn(`Could not download the hand model (${e.message}); the game will load it online.`);
  }
}
