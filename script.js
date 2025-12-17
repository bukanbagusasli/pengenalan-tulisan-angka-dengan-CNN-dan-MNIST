const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// ===== CANVAS SETUP =====
ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = "white";
ctx.lineWidth = 12;
ctx.lineCap = "round";
ctx.imageSmoothingEnabled = true;

let drawing = false;

// ===== DRAW EVENTS =====
canvas.addEventListener("mousedown", () => {
  drawing = true;
  ctx.beginPath();
});

canvas.addEventListener("mouseup", () => {
  drawing = false;
  ctx.beginPath();
});

canvas.addEventListener("mouseleave", () => {
  drawing = false;
  ctx.beginPath();
});

canvas.addEventListener("mousemove", draw);

function draw(e) {
  if (!drawing) return;

  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  ctx.lineTo(x, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x, y);
}

// ===== CLEAR =====
function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById("result").innerText = "Hasil Prediksi: -";

  document.querySelectorAll(".bar").forEach(bar => {
    bar.style.height = "0%";
    bar.innerText = "";
  });
}

// ===== PREDICT =====
function predict() {
  const dataURL = canvas.toDataURL("image/png");

  fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image: dataURL })
  })
    .then(res => res.json())
    .then(data => {
      document.getElementById("result").innerHTML =
        `Prediksi: <b>${data.prediction}</b><br>
         Confidence: <b>${data.confidence}%</b>`;

      drawChart(data.probabilities);
    })
    .catch(err => {
      console.error(err);
      document.getElementById("result").innerText = "Gagal memprediksi";
    });
}

// ===== BAR CHART =====
function drawChart(probs) {
  const bars = document.querySelectorAll(".bar");
  probs.forEach((p, i) => {
    bars[i].style.height = `${p * 100}%`;
    bars[i].innerText = `${Math.round(p * 100)}%`;
  });
}

// ===== DARK / LIGHT MODE =====
function toggleMode() {
  document.body.classList.toggle("light");
}
