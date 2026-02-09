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

// Твой Python-сервер должен быть запущен на 8000
const UPSCALE_URL = "http://localhost:8000/upscale";
const PREPROCESS_URL = "http://localhost:8000/preprocess";


let originalFile = null;
let originalDataUrl = null;
let processedObjectUrl = null;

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

async function upscaleOnServer(file, scale) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("scale", String(scale));
  fd.append("preprocess", "1");
  fd.append("mode", "soft");


  const resp = await fetch(UPSCALE_URL, { method: "POST", body: fd });
  if (!resp.ok) {
    const msg = await resp.text().catch(() => "");
    throw new Error(`Upscale error: ${resp.status} ${resp.statusText} ${msg}`);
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


  await worker.setParameters({
    tessedit_pageseg_mode: "6",
    preserve_interword_spaces: "1",
  });

  const { data } = await worker.recognize(imageEl);
  await worker.terminate();
  return (data.text || "").trim();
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
});

btnCopy.addEventListener("click", async () => {
  if (!textOut.value) return;
  await navigator.clipboard.writeText(textOut.value);
  setStatus("Текст скопирован ✅", 1);
  setTimeout(() => setStatus("Готово.", 0), 1000);
});

btnProcess.addEventListener("click", async () => {
  if (!originalFile || !originalDataUrl) return;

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
      const scale = Number(scaleSelect.value || 4);
      setStatus("Upscale (SwinIR) на сервере...", 0.15);

      const blob = await upscaleOnServer(originalFile, scale);
      processedObjectUrl = URL.createObjectURL(blob);
      imgProcessed.src = processedObjectUrl;

      await new Promise((resolve, reject) => {
        imgProcessed.onload = resolve;
        imgProcessed.onerror = reject;
      });

      setStatus("Upscale готов. Запускаю OCR...", 0.35);
      ocrSource = imgProcessed;
        } else {
      setStatus("Upscale не нужен. Делаю preprocess на сервере...", 0.25);

      const blob = await preprocessOnServer(originalFile);
      processedObjectUrl = URL.createObjectURL(blob);
      imgProcessed.src = processedObjectUrl;

      await new Promise((resolve, reject) => {
        imgProcessed.onload = resolve;
        imgProcessed.onerror = reject;
      });

      setStatus("Preprocess готов. Запускаю OCR...", 0.35);
      ocrSource = imgProcessed;   // ВАЖНО: OCR по обработанной картинке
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
