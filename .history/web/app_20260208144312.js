const fileInput = document.getElementById("fileInput");
const imgOriginal = document.getElementById("imgOriginal");
const imgProcessed = document.getElementById("imgProcessed");

const autoUpscale = document.getElementById("autoUpscale");
const minWidth = document.getElementById("minWidth");
const scaleSelect = document.getElementById("scaleSelect");
const langSelect = document.getElementById("langSelect");

const btnProcess = document.getElementById("btnProcess");
const btnClear = document.getElementById("btnClear");
const btnCopy = document.getElementById("btnCopy");

const statusText = document.getElementById("statusText");
const progress = document.getElementById("progress");
const textOut = document.getElementById("textOut");
const origWrap = document.getElementById("origWrap");
const selBox = document.getElementById("selBox");


// Твой Python-сервер должен быть запущен на 8000
const UPSCALE_URL = "http://localhost:8000/upscale";
const PREPROCESS_URL = "http://localhost:8000/preprocess";

let originalFile = null;
let originalDataUrl = null;
let processedObjectUrl = null;

// --------------------
// ROI selection state
// --------------------
let isSelecting = false;
let startX = 0, startY = 0;      // в координатах контейнера (px)
let roi = null;                  // {x,y,w,h} в координатах отображаемого изображения (px)

function hideSelection() {
  roi = null;
  selBox.classList.add("hidden");
}

function clamp(n, min, max) {
  return Math.max(min, Math.min(max, n));
}

function getImageRectInWrap() {
  // bounding rect imgOriginal в координатах страницы
  return imgOriginal.getBoundingClientRect();
}

function getPointInImage(e) {
  const r = getImageRectInWrap();
  const x = clamp(e.clientX - r.left, 0, r.width);
  const y = clamp(e.clientY - r.top, 0, r.height);
  return { x, y, w: r.width, h: r.height };
}

function drawSelectionBox(x1, y1, x2, y2) {
  const left = Math.min(x1, x2);
  const top = Math.min(y1, y2);
  const width = Math.abs(x2 - x1);
  const height = Math.abs(y2 - y1);

  // минимальный размер, чтобы не было случайного клика
  if (width < 5 || height < 5) {
    selBox.classList.add("hidden");
    roi = null;
    return;
  }

  selBox.classList.remove("hidden");
  selBox.style.left = `${left}px`;
  selBox.style.top = `${top}px`;
  selBox.style.width = `${width}px`;
  selBox.style.height = `${height}px`;

  roi = { x: left, y: top, w: width, h: height };
}

// События выделения: на картинке-оригинале
origWrap.addEventListener("mousedown", (e) => {
  if (!originalDataUrl) return;
  // только ЛКМ
  if (e.button !== 0) return;

  isSelecting = true;
  const p = getPointInImage(e);
  startX = p.x;
  startY = p.y;

  // показать маленькую рамку сразу
  drawSelectionBox(startX, startY, startX + 1, startY + 1);
});

window.addEventListener("mousemove", (e) => {
  if (!isSelecting) return;
  const p = getPointInImage(e);
  drawSelectionBox(startX, startY, p.x, p.y);
});

window.addEventListener("mouseup", (e) => {
  if (!isSelecting) return;
  isSelecting = false;
  const p = getPointInImage(e);
  drawSelectionBox(startX, startY, p.x, p.y);
});

// ПКМ — быстро убрать выделение
origWrap.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  hideSelection();
});


function setStatus(text, p = null) {
  statusText.textContent = text;
  if (p === null) return;
  progress.value = Math.max(0, Math.min(1, p));
}

function revokeProcessedUrl() {
  if (processedObjectUrl) {
    URL.revokeObjectURL(processedObjectUrl);
    processedObjectUrl = null;
  }
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

function dataUrlToImage(dataUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = dataUrl;
  });
}

async function cropRoiToBlob(file, roiPx) {
  // roiPx в координатах отображаемого imgOriginal (px)
  // Переводим в natural coords
  const img = await dataUrlToImage(await fileToDataUrl(file));
  const rect = imgOriginal.getBoundingClientRect();

  const scaleX = img.naturalWidth / rect.width;
  const scaleY = img.naturalHeight / rect.height;

  const sx = Math.round(roiPx.x * scaleX);
  const sy = Math.round(roiPx.y * scaleY);
  const sw = Math.round(roiPx.w * scaleX);
  const sh = Math.round(roiPx.h * scaleY);

  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, sw);
  canvas.height = Math.max(1, sh);

  const ctx = canvas.getContext("2d", { willReadFrequently: false });
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);

  return await new Promise((resolve) => {
    canvas.toBlob((b) => resolve(b), "image/png", 1.0);
  });
}


async function upscaleOnServer(file, scale) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("scale", String(scale));

  // важное: просим сервер сделать OCR-friendly preprocess
  fd.append("preprocess", "1");
  fd.append("mode", "soft");

  const resp = await fetch(UPSCALE_URL, { method: "POST", body: fd });
  if (!resp.ok) {
    const msg = await resp.text().catch(() => "");
    throw new Error(`Upscale error: ${resp.status} ${resp.statusText} ${msg}`);
  }
  return await resp.blob(); // PNG
}

async function preprocessOnServer(file) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("mode", "soft");

  const resp = await fetch(PREPROCESS_URL, { method: "POST", body: fd });
  if (!resp.ok) {
    const msg = await resp.text().catch(() => "");
    throw new Error(`Preprocess error: ${resp.status} ${resp.statusText} ${msg}`);
  }
  return await resp.blob(); // PNG
}

async function runOCR(imageEl, lang) {
  const worker = await Tesseract.createWorker(lang, 1, {
    logger: (m) => {
      if (m.status === "recognizing text" && typeof m.progress === "number") {
        setStatus(`OCR: ${(m.progress * 100).toFixed(0)}%`, m.progress);
      }
    },
  });

  await worker.setParameters({
    tessedit_pageseg_mode: "6",
    preserve_interword_spaces: "1",
  });

  const { data } = await worker.recognize(imageEl);
  await worker.terminate();
  return (data.text || "").trim();
}

fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  originalFile = file;
  revokeProcessedUrl();
  textOut.value = "";
  imgProcessed.src = "";

  setStatus("Читаю изображение...", 0.05);
  originalDataUrl = await fileToDataUrl(file);
  imgOriginal.src = originalDataUrl;

  btnProcess.disabled = false;
  setStatus("Готово. Нажми «Обработать».", 0);
});

btnClear.addEventListener("click", () => {
  originalFile = null;
  originalDataUrl = null;
  fileInput.value = "";
  imgOriginal.src = "";
  revokeProcessedUrl();
  imgProcessed.src = "";
  textOut.value = "";
  btnProcess.disabled = true;
  setStatus("Выбери изображение.", 0);
  progress.value = 0;
  hideSelection();

});

btnCopy.addEventListener("click", async () => {
  if (!textOut.value) return;
  await navigator.clipboard.writeText(textOut.value);
  setStatus("Текст скопирован ✅", 1);
  setTimeout(() => setStatus("Готово.", 0), 1000);
});

btnProcess.addEventListener("click", async () => {
  if (!originalFile || !originalDataUrl) return;
  // если есть выделение — работаем только по ROI
let inputFile = originalFile;

if (roi) {
  setStatus("Вырезаю выделенную область...", 0.08);
  const roiBlob = await cropRoiToBlob(originalFile, roi);
  inputFile = new File([roiBlob], "roi.png", { type: "image/png" });
}


  btnProcess.disabled = true;
  textOut.value = "";
  revokeProcessedUrl();
  progress.value = 0;

  try {
    setStatus("Определяю размер...", 0.05);
    const imgMeta = await dataUrlToImage(originalDataUrl);

    const threshold = Number(minWidth.value || 900);
    const needUpscale = autoUpscale.checked && imgMeta.naturalWidth < threshold;

    let ocrSource = imgOriginal;

    if (needUpscale) {
      const scale = Number(scaleSelect.value || 2); // для текста чаще лучше x2
      setStatus(`Upscale x${scale} + preprocess на сервере...`, 0.15);

      const blob = await upscaleOnServer(inputFile, scale);
      processedObjectUrl = URL.createObjectURL(blob);
      imgProcessed.src = processedObjectUrl;

      await new Promise((resolve, reject) => {
        imgProcessed.onload = resolve;
        imgProcessed.onerror = reject;
      });

      setStatus("Готово. Запускаю OCR...", 0.35);
      ocrSource = imgProcessed;
    } else {
      // ВАЖНО: даже если upscale не нужен — делаем preprocess на сервере
      setStatus("Upscale не нужен. Делаю preprocess на сервере...", 0.15);

      const blob = await preprocessOnServer(inputFile);
      processedObjectUrl = URL.createObjectURL(blob);
      imgProcessed.src = processedObjectUrl;

      await new Promise((resolve, reject) => {
        imgProcessed.onload = resolve;
        imgProcessed.onerror = reject;
      });

      setStatus("Preprocess готов. Запускаю OCR...", 0.35);
      ocrSource = imgProcessed;
    }

    const lang = langSelect.value || "rus";
    const text = await runOCR(ocrSource, lang);

    textOut.value = text;
    setStatus("Готово ✅", 1);
  } catch (err) {
    console.error(err);
    setStatus(`Ошибка: ${err.message || String(err)}`, 0);
  } finally {
    btnProcess.disabled = false;
  }
});
