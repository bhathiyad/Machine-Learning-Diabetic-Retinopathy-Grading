// Diabetic retinopathy grader: runs the converted EfficientNet-B0 model in the browser.
// The ONNX graph already contains the lighting correction, the 4-rotation averaging and the model,
// so this file only has to: decode the photo, resize it to 512 px, run the model, and turn the score into a grade.

const SIZE = 512;
const CUTS = [0.5, 1.5, 2.5, 3.5];
const GRADES = [
  ["0 No DR", "No diabetic retinopathy", "below 0.5"],
  ["1 Mild", "Mild", "0.5 to 1.5"],
  ["2 Moderate", "Moderate", "1.5 to 2.5"],
  ["3 Severe", "Severe", "2.5 to 3.5"],
  ["4 Proliferative", "Proliferative", "3.5 and above"],
];

const $ = (id) => document.getElementById(id);
const fileInput = $("file"), drop = $("drop"), preview = $("preview");
const rateBtn = $("rate"), statusEl = $("status"), resultEl = $("result");

let session = null;
let chosenFile = null;

ort.env.wasm.wasmPaths = new URL("lib/", document.baseURI).href;   // absolute, so it also works under /repo-name/

// ---- load the model once, with a download percentage --------------------------------------
async function loadModel() {
  try {
    const resp = await fetch("model/model.onnx");
    if (!resp.ok) throw new Error("model download failed (" + resp.status + ")");
    const total = Number(resp.headers.get("Content-Length")) || 0;
    const reader = resp.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      if (total) statusEl.textContent = "Loading the model... " + Math.round((got / total) * 100) + "%";
    }
    const bytes = new Uint8Array(got);
    let offset = 0;
    for (const p of parts) { bytes.set(p, offset); offset += p.length; }
    statusEl.textContent = "Starting the model...";
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    statusEl.textContent = chosenFile ? "Model ready. Click 'Rate this photo'." : "Model ready. Choose a retina photo.";
    updateButton();
  } catch (err) {
    statusEl.textContent = "Could not load the model: " + err.message;
  }
}

function updateButton() { rateBtn.disabled = !(session && chosenFile); }

// ---- choose a photo -----------------------------------------------------------------------
function chooseFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png)$/.test(file.type)) {
    statusEl.textContent = "Please choose a JPG or PNG photo.";
    return;
  }
  chosenFile = file;
  preview.src = URL.createObjectURL(file);
  preview.style.display = "block";
  resultEl.style.display = "none";
  statusEl.textContent = session ? "Model ready. Click 'Rate this photo'." : statusEl.textContent;
  updateButton();
}
fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  chooseFile(e.dataTransfer.files[0]);
});

// ---- preprocessing ------------------------------------------------------------------------
// Bilinear resize that follows tf.image.resize (half-pixel centres, no anti-aliasing),
// which is what the training notebook used. Output: Float32Array, 512 x 512 x 3, values 0-255.
function resizeBilinear(rgba, sw, sh, size) {
  const out = new Float32Array(size * size * 3);
  const scaleX = sw / size, scaleY = sh / size;
  const x0s = new Int32Array(size), x1s = new Int32Array(size), wxs = new Float32Array(size);
  for (let x = 0; x < size; x++) {
    let fx = (x + 0.5) * scaleX - 0.5;
    if (fx < 0) fx = 0;
    const x0 = Math.min(Math.floor(fx), sw - 1);
    x0s[x] = x0; x1s[x] = Math.min(x0 + 1, sw - 1); wxs[x] = fx - x0;
  }
  let o = 0;
  for (let y = 0; y < size; y++) {
    let fy = (y + 0.5) * scaleY - 0.5;
    if (fy < 0) fy = 0;
    const y0 = Math.min(Math.floor(fy), sh - 1), y1 = Math.min(y0 + 1, sh - 1), wy = fy - y0;
    const r0 = y0 * sw * 4, r1 = y1 * sw * 4;
    for (let x = 0; x < size; x++) {
      const a = x0s[x] * 4, b = x1s[x] * 4, wx = wxs[x];
      for (let c = 0; c < 3; c++) {
        const top = rgba[r0 + a + c] * (1 - wx) + rgba[r0 + b + c] * wx;
        const bottom = rgba[r1 + a + c] * (1 - wx) + rgba[r1 + b + c] * wx;
        out[o++] = top * (1 - wy) + bottom * wy;
      }
    }
  }
  return out;
}

async function photoToTensor(file) {
  // imageOrientation "none": keep the pixels as stored, like the Python code does
  const bmp = await createImageBitmap(file, { imageOrientation: "none", colorSpaceConversion: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = bmp.width; canvas.height = bmp.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height);
  bmp.close();
  const data = resizeBilinear(img.data, img.width, img.height, SIZE);
  return new ort.Tensor("float32", data, [SIZE, SIZE, 3]);
}

function scoreToGrade(score) { return CUTS.filter((c) => score >= c).length; }

// ---- run the model ------------------------------------------------------------------------
async function rate() {
  rateBtn.disabled = true;
  statusEl.textContent = "Grading (4 rotations)... this can take several seconds.";
  await new Promise((r) => setTimeout(r, 30));           // let the message paint first
  try {
    const t0 = performance.now();
    const tensor = await photoToTensor(chosenFile);
    const out = await session.run({ [session.inputNames[0]]: tensor });
    const score = out[session.outputNames[0]].data[0];
    const seconds = (performance.now() - t0) / 1000;
    const grade = scoreToGrade(score);
    window.lastScore = score;                              // handy for testing in the browser console

    $("gradeLabel").textContent = "Predicted grade: " + GRADES[grade][0];
    $("score").textContent = score.toFixed(2);
    $("referable").textContent = grade >= 2 ? "Yes" : "No";
    $("referable").className = grade >= 2 ? "yes" : "no";
    $("time").textContent = seconds.toFixed(1) + " s";
    $("scale").innerHTML = GRADES.map((g, i) =>
      `<tr class="${i === grade ? "hit" : ""}"><td>${i}</td><td>${g[1]}</td><td>${g[2]}</td></tr>`).join("");
    resultEl.style.display = "block";
    statusEl.textContent = "Done.";
  } catch (err) {
    statusEl.textContent = "Could not grade this photo: " + err.message;
  }
  updateButton();
}
rateBtn.addEventListener("click", rate);

loadModel();
