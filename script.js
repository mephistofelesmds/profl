function extractFeatures(img) {
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const SIZE = 516;
  canvas.width = SIZE; canvas.height = SIZE;
  ctx.drawImage(img, 0, 0, SIZE, SIZE);

  const data = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const total = data.length / 4;

  let dark = 0, purple = 0, bright = 0, gray = 0, deepPurple = 0;
  let sumBrightness = 0, sumSq = 0;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i+1], b = data[i+2];
    const brightness = (r + g + b) / 3;
    sumBrightness += brightness;
    sumSq += brightness * brightness;

    if (brightness < 80) dark++;
    if (brightness > 200) bright++;
    if (b > 100 && r > 60 && g < 110 && b > g) purple++;
    if (b > 70 && r > 30 && r < 120 && g < 60 && b > g) deepPurple++;

    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    if (max - min < 25) gray++;
  }

  const avgBrightness = sumBrightness / total;
  const variance = sumSq / total - avgBrightness * avgBrightness;
  const contrast = Math.sqrt(variance) / 255;

  return [
    dark / total, purple / total, bright / total,
    avgBrightness / 255, contrast, gray / total,
    deepPurple / total, (dark + deepPurple) / total
  ];
}

class MiniNN {
  constructor(inputSize, hiddenSize = 8, outputSize = 1) {
    this.lr = 0.05;
    this.W1 = Array.from({length: hiddenSize}, () =>
      Array.from({length: inputSize}, () => Math.random() * 2 - 1));
    this.b1 = Array(hiddenSize).fill(0);
    this.W2 = Array.from({length: outputSize}, () =>
      Array.from({length: hiddenSize}, () => Math.random() * 2 - 1));
    this.b2 = Array(outputSize).fill(0);
  }
  relu(x) { return x > 0 ? x : 0; }
  sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  forward(x) {
    const h = this.W1.map((row, i) => {
      let sum = this.b1[i];
      for (let j = 0; j < x.length; j++) sum += row[j] * x[j];
      return this.relu(sum);
    });
    const o = this.W2.map((row, i) => {
      let sum = this.b2[i];
      for (let j = 0; j < h.length; j++) sum += row[j] * h[j];
      return this.sigmoid(sum);
    });
    return { h, o };
  }
  train(x, y, epochs = 400) {
    for (let e = 0; e < epochs; e++) {
      const { h, o } = this.forward(x);
      const err = o[0] - y;
      const dO = err * o[0] * (1 - o[0]);
      for (let i = 0; i < this.W2[0].length; i++) this.W2[0][i] -= this.lr * dO * h[i];
      this.b2[0] -= this.lr * dO;
      for (let i = 0; i < h.length; i++) {
        if (h[i] <= 0) continue;
        const dH = dO * this.W2[0][i];
        for (let j = 0; j < x.length; j++) this.W1[i][j] -= this.lr * dH * x[j];
        this.b1[i] -= this.lr * dH;
      }
    }
  }
  predict(x) { return this.forward(x).o[0]; }
}

const TRAIN_SAMPLES = [
  { f: [0.70, 0.15, 0.05, 0.25, 0.50, 0.10, 0.10, 0.80], y: 0.95 },
  { f: [0.65, 0.10, 0.05, 0.30, 0.45, 0.15, 0.08, 0.73], y: 0.90 },
  { f: [0.40, 0.02, 0.10, 0.50, 0.40, 0.30, 0.01, 0.41], y: 0.60 },
  { f: [0.20, 0.00, 0.30, 0.75, 0.35, 0.50, 0.00, 0.20], y: 0.35 },
  { f: [0.10, 0.00, 0.50, 0.90, 0.30, 0.60, 0.00, 0.10], y: 0.20 },
  { f: [0.632, 0.01, 0.015, 0.202, 0.223, 0.636, 0.004, 0.636], y: 0.05 },
  { f: [0.606, 0.355, 0.01, 0.197, 0.216, 0.608, 0.024, 0.63], y: 0.8 },
  { f: [0.163, 0.006, 0.38, 0.639, 0.279, 0.475, 0, 0.163], y: 0.3},
  { f: [0.572, 0.023, 0.025, 0.24, 0.228, 0.544, 0, 0.572], y: 0.88},
  { f: [0.891, 0.018, 0.013, 0.124, 0.182, 0.919, 0.001, 0.892], y: 0.91},
];

const net = new MiniNN(8, 8, 1);

function analyzeHeader(img) {
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const SIZE = 256;
  canvas.width = SIZE; canvas.height = SIZE;
  ctx.drawImage(img, 0, 0, SIZE, SIZE);

  const data = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const headerH = Math.floor(SIZE * 0.25);

  let left = [0,0,0], right = [0,0,0], countL = 0, countR = 0;
  for (let y = 0; y < headerH; y++) {
    for (let x = 0; x < SIZE; x++) {
      const i = (y * SIZE + x) * 4;
      if (x < SIZE / 2) {
        left[0]+=data[i]; left[1]+=data[i+1]; left[2]+=data[i+2]; countL++;
      } else {
        right[0]+=data[i]; right[1]+=data[i+1]; right[2]+=data[i+2]; countR++;
      }
    }
  }
  left = left.map(v => Math.round(v / countL));
  right = right.map(v => Math.round(v / countR));
  const diff = Math.abs(left[0]-right[0]) + Math.abs(left[1]-right[1]) + Math.abs(left[2]-right[2]);
  return { left, right, hasGradient: diff > 60, diff };
}

async function readText(imgElement) {
  const { data: { text } } = await Tesseract.recognize(imgElement, 'rus+eng');
  return text || '';
}

function analyzeText(text) {
  const symbols = (text.match(/[✧⊹♪★☆♡°•꧔⌑⊱⊰]/g) || []).length;
  const emojis = (text.match(/\p{Extended_Pictographic}/gu) || []).length;
  const hasUsername = /@[a-zA-Z0-9_]{4,}/.test(text);
  const lines = text.split('\n').filter(l => l.trim()).length;
  const length = text.replace(/\s/g, '').length;
  return { symbols, emojis, hasUsername, lines, length, raw: text };
}

function scoreProfile({ textStats, header, features }) {
  let score = 5;

  if (textStats.symbols >= 2) score += 1.2;
  if (textStats.symbols > 8) score -= 0.5;
  if (textStats.emojis >= 1 && textStats.emojis <= 5) score += 0.5;
  if (textStats.emojis > 8) score -= 0.5;
  if (textStats.hasUsername) score += 0.3;
  if (textStats.lines >= 2 && textStats.lines <= 4) score += 0.4;
  if (textStats.length > 120) score -= 0.5;

  if (header.hasGradient) score += 1.0;
  if (header.diff > 120) score += 0.5;

  if (features[0] > 0.5) score += 1.0;
  if (features[1] > 0.03) score += 0.8;

  return Math.max(1, Math.min(10, Math.round(score * 10) / 10));
}

function trainNet() {
  for (const s of TRAIN_SAMPLES) net.train(s.f, s.y, 400);
}

const upload = document.getElementById('upload');
const preview = document.getElementById('preview');
const previewWrap = document.getElementById('previewWrap');
const loader = document.getElementById('loader');
const resultBox = document.getElementById('result');
const scoreEl = document.getElementById('score');
const verdictEl = document.getElementById('verdict');
const adviceEl = document.getElementById('advice');
const debugEl = document.getElementById('debug');

upload.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async (ev) => {
    preview.src = ev.target.result;
    previewWrap.classList.remove('hidden');
    loader.classList.remove('hidden');
    resultBox.classList.add('hidden');

    preview.onload = async () => {
      try {
        const features = extractFeatures(preview);
        const header = analyzeHeader(preview);
        const text = await readText(preview);
        const textStats = analyzeText(text);
        const nnRaw = net.predict(features);
        const ruleScore = scoreProfile({ textStats, header, features });
        const finalScore = Math.round((ruleScore * 0.5 + (1 + nnRaw * 9) * 0.5) * 10) / 10;

        scoreEl.textContent = finalScore;
        verdictEl.textContent = finalScore >= 9 ? 'ах.. ах.... боже' :
                                finalScore >= 7 ? 'не ну пикольна' :
                                finalScore >= 6 ? 'кажется лучше' :
                                finalScore >= 5 ? 'норм или стрем?' :
                                finalScore >= 4 ? 'не знаю' :
                                finalScore >= 3 ? 'слабо' :
                                                  'кринж';
        adviceEl.textContent = '';

        debugEl.textContent = JSON.stringify({
          features: features.map(v => +v.toFixed(3)),
          header,
          textStats: { ...textStats, raw: text.slice(0, 400) },
          nnRaw: +nnRaw.toFixed(3),
          ruleScore
        }, null, 2);

        resultBox.classList.remove('hidden');
      } catch (err) {
        alert('Ошибка анализа: ' + err.message);
      } finally {
        loader.classList.add('hidden');
      }
    };
  };
  reader.readAsDataURL(file);
});

document.getElementById('trainBtn').addEventListener('click', trainNet);
trainNet();