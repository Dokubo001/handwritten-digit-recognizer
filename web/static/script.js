const canvas = document.querySelector('#drawing');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const hint = document.querySelector('#canvas-hint');
const message = document.querySelector('#message');
const button = document.querySelector('#predict');
const value = document.querySelector('#result-value');
const resultText = document.querySelector('#result-text');
const bars = document.querySelector('#bars');
let drawing = false;
let hasInk = false;

function resetCanvas() {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 23;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  hasInk = false;
  hint.hidden = false;
  value.textContent = '—';
  resultText.textContent = 'Your result will appear here.';
  message.textContent = 'Tip: Draw one large digit near the center for the best result.';
  message.classList.remove('error');
  renderBars(Array(10).fill(0), -1);
}

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) * canvas.width / rect.width,
           y: (event.clientY - rect.top) * canvas.height / rect.height };
}

canvas.addEventListener('pointerdown', event => {
  event.preventDefault();
  canvas.setPointerCapture(event.pointerId);
  drawing = true;
  hasInk = true;
  hint.hidden = true;
  const { x, y } = point(event);
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + 0.01, y + 0.01);
  ctx.stroke();
});
canvas.addEventListener('pointermove', event => {
  if (!drawing) return;
  const { x, y } = point(event);
  ctx.lineTo(x, y);
  ctx.stroke();
});
canvas.addEventListener('pointerup', () => { drawing = false; });
canvas.addEventListener('pointercancel', () => { drawing = false; });
document.querySelector('#clear').addEventListener('click', resetCanvas);

function renderBars(scores, winner) {
  bars.replaceChildren();
  scores.forEach((score, digit) => {
    const column = document.createElement('div');
    column.className = `bar-column${digit === winner ? ' active' : ''}`;
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.height = `${Math.max(4, score * 100)}%`;
    track.append(fill);
    const label = document.createElement('span');
    label.textContent = digit;
    column.append(track, label);
    bars.append(column);
  });
}

button.addEventListener('click', async () => {
  if (!hasInk) {
    message.textContent = 'Draw a digit on the canvas first.';
    message.classList.add('error');
    return;
  }
  button.disabled = true;
  button.textContent = 'Analyzing…';
  message.classList.remove('error');
  message.textContent = 'Preparing the image and running the model…';
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: canvas.toDataURL('image/png') })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not get a prediction.');
    value.textContent = data.digit;
    const confidence = (data.scores[data.digit] * 100).toFixed(1);
    resultText.textContent = `${confidence}% model confidence for digit ${data.digit}`;
    message.textContent = 'Prediction complete. Draw another digit to test the model again.';
    renderBars(data.scores, data.digit);
  } catch (error) {
    message.textContent = error.message;
    message.classList.add('error');
  } finally {
    button.disabled = false;
    button.innerHTML = 'Predict digit <span>↗</span>';
  }
});

resetCanvas();
