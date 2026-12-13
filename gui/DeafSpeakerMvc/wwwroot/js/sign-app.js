import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const MARGIN_RATIO = 0.20;
const CROP_SIZE = 224;
const TARGET_INFERENCE_FPS = 12;
const INFERENCE_INTERVAL_MS = 1000 / TARGET_INFERENCE_FPS;
const REPEAT_COOLDOWN_MS = 1200;
const NO_HAND_SPACE_DELAY_MS = 2000;

class LetterStabilizer {
    constructor(confidenceThreshold, stabilityFrames, cooldownMs, noHandSpaceDelayMs) {
        this.confidenceThreshold = confidenceThreshold;
        this.stabilityFrames = stabilityFrames;
        this.cooldownMs = cooldownMs;
        this.noHandSpaceDelayMs = noHandSpaceDelayMs;
        this.reset();
    }

    updateConfig(confidenceThreshold, stabilityFrames) {
        this.confidenceThreshold = confidenceThreshold;
        this.stabilityFrames = stabilityFrames;
    }

    reset() {
        this.candidateLetter = null;
        this.consecutiveCount = 0;
        this.lastCommittedLetter = null;
        this.lastCommittedTime = 0;
        this.noHandStartTime = null;
    }

    markHandPresent() {
        this.noHandStartTime = null;
    }

    processPrediction(letter, confidence, nowMs) {
        if (!letter || confidence < this.confidenceThreshold) {
            this.candidateLetter = null;
            this.consecutiveCount = 0;
            return { committed: null, candidate: null, progress: 0 };
        }

        if (letter === this.candidateLetter) {
            this.consecutiveCount += 1;
        } else {
            this.candidateLetter = letter;
            this.consecutiveCount = 1;
        }

        const progress = Math.min(1, this.consecutiveCount / this.stabilityFrames);

        if (this.consecutiveCount >= this.stabilityFrames) {
            const isSameAsPrevious = letter === this.lastCommittedLetter;
            const withinCooldown = (nowMs - this.lastCommittedTime) < this.cooldownMs;

            if (isSameAsPrevious && withinCooldown) {
                return { committed: null, candidate: this.candidateLetter, progress: 1 };
            }

            this.lastCommittedLetter = letter;
            this.lastCommittedTime = nowMs;
            this.candidateLetter = null;
            this.consecutiveCount = 0;
            return { committed: letter, candidate: letter, progress: 1 };
        }

        return { committed: null, candidate: this.candidateLetter, progress };
    }

    processNoHand(nowMs, hasActiveWord) {
        this.candidateLetter = null;
        this.consecutiveCount = 0;

        if (!hasActiveWord) {
            this.noHandStartTime = null;
            return false;
        }

        if (this.noHandStartTime === null) {
            this.noHandStartTime = nowMs;
            return false;
        }

        if ((nowMs - this.noHandStartTime) >= this.noHandSpaceDelayMs) {
            this.noHandStartTime = null;
            this.lastCommittedLetter = null;
            return true;
        }

        return false;
    }
}

const elements = {
    video: document.getElementById("webcamVideo"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    cropCanvas: document.getElementById("cropCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    cameraLiveDot: document.getElementById("cameraLiveDot"),
    cameraToggleBtn: document.getElementById("cameraToggleBtn"),
    hubStatusBadge: document.getElementById("hubStatusBadge"),
    handStatusBadge: document.getElementById("handStatusBadge"),
    activeModelBadge: document.getElementById("activeModelBadge"),
    detectedLetter: document.getElementById("detectedLetter"),
    confidencePercent: document.getElementById("confidencePercent"),
    confidenceBar: document.getElementById("confidenceBar"),
    inferenceMs: document.getElementById("inferenceMs"),
    fpsValue: document.getElementById("fpsValue"),
    statusMessage: document.getElementById("statusMessage"),
    languageSelect: document.getElementById("languageSelect"),
    modelSelect: document.getElementById("modelSelect"),
    confidenceSlider: document.getElementById("confidenceSlider"),
    confidenceThresholdValue: document.getElementById("confidenceThresholdValue"),
    stabilitySlider: document.getElementById("stabilitySlider"),
    stabilityFramesValue: document.getElementById("stabilityFramesValue"),
    currentWordPreview: document.getElementById("currentWordPreview"),
    candidateLetterBadge: document.getElementById("candidateLetterBadge"),
    stabilityProgressBar: document.getElementById("stabilityProgressBar"),
    sentenceOutput: document.getElementById("sentenceOutput"),
    autoSpaceToggle: document.getElementById("autoSpaceToggle"),
    autoSpeakToggle: document.getElementById("autoSpeakToggle"),
    speakBtn: document.getElementById("speakBtn"),
    spaceBtn: document.getElementById("spaceBtn"),
    deleteBtn: document.getElementById("deleteBtn"),
    clearBtn: document.getElementById("clearBtn"),
    modelAvailabilityData: document.getElementById("modelAvailabilityData")
};

const overlayCtx = elements.overlayCanvas.getContext("2d");
const cropCtx = elements.cropCanvas.getContext("2d");

const state = {
    modelAvailability: parseModelAvailability(),
    handLandmarker: null,
    mediaStream: null,
    isCameraRunning: false,
    animationFrameId: null,
    lastVideoTime: -1,
    lastInferenceSentTime: 0,
    isPredictionInFlight: false,
    fpsFrameCount: 0,
    fpsWindowStart: performance.now(),
    voices: [],
    hubConnection: null,
    isHubConnected: false
};

const stabilizer = new LetterStabilizer(
    parseFloat(elements.confidenceSlider.value),
    parseInt(elements.stabilitySlider.value, 10),
    REPEAT_COOLDOWN_MS,
    NO_HAND_SPACE_DELAY_MS
);

function parseModelAvailability() {
    if (!elements.modelAvailabilityData) {
        return {};
    }

    try {
        return JSON.parse(elements.modelAvailabilityData.textContent || "{}");
    } catch {
        return {};
    }
}

function getActiveModelKey() {
    return `${elements.languageSelect.value}_${elements.modelSelect.value}`;
}

function isActiveModelLoaded() {
    const key = getActiveModelKey();
    return Boolean(state.modelAvailability[key]);
}

function showStatusMessage(message) {
    if (!message) {
        elements.statusMessage.textContent = "";
        elements.statusMessage.classList.add("d-none");
        return;
    }

    elements.statusMessage.textContent = message;
    elements.statusMessage.classList.remove("d-none");
}

function updateActiveModelUI() {
    const key = getActiveModelKey();
    const loaded = isActiveModelLoaded();
    const isArabic = elements.languageSelect.value === "ar";
    const direction = isArabic ? "rtl" : "ltr";

    elements.sentenceOutput.setAttribute("dir", direction);
    elements.currentWordPreview.setAttribute("dir", direction);

    if (loaded) {
        elements.activeModelBadge.textContent = `${key}: Ready`;
        elements.activeModelBadge.className = "status-pill status-pill-ok";
        showStatusMessage("");
    } else {
        elements.activeModelBadge.textContent = `${key}: Missing`;
        elements.activeModelBadge.className = "status-pill status-pill-error";
        showStatusMessage(`Model '${key}' is not loaded. Add ${key}.onnx and ${elements.languageSelect.value}_labels.json to OnnxModels/ and restart.`);
    }
}

function setHandBadge(text, variant) {
    elements.handStatusBadge.textContent = text;
    elements.handStatusBadge.className = `status-pill ${variant}`;
}

function setHubBadge(text, variant) {
    elements.hubStatusBadge.textContent = text;
    elements.hubStatusBadge.className = `status-pill ${variant}`;
}

function updateTelemetry(letter, confidence, latencyMs) {
    const clamped = Math.max(0, Math.min(1, confidence || 0));
    const percent = Math.round(clamped * 100);

    elements.detectedLetter.textContent = letter || "-";
    elements.confidencePercent.textContent = `${percent}%`;
    elements.confidenceBar.style.width = `${percent}%`;
    elements.inferenceMs.textContent = `${Number(latencyMs || 0).toFixed(1)} ms`;
}

function updateStabilityUI(candidate, progress) {
    elements.candidateLetterBadge.textContent = candidate ? `Hold: ${candidate}` : "Hold: -";
    elements.stabilityProgressBar.style.width = `${Math.round(Math.max(0, Math.min(1, progress)) * 100)}%`;
}

function extractCurrentWord(sentence) {
    if (!sentence || sentence.endsWith(" ")) {
        return "";
    }

    const lastSpaceIndex = sentence.lastIndexOf(" ");
    return lastSpaceIndex >= 0 ? sentence.substring(lastSpaceIndex + 1) : sentence;
}

function refreshCurrentWordPreview() {
    const currentWord = extractCurrentWord(elements.sentenceOutput.value);
    elements.currentWordPreview.textContent = currentWord.length > 0 ? currentWord : "-";
}

function loadSpeechVoices() {
    if (!("speechSynthesis" in window)) {
        return;
    }

    state.voices = window.speechSynthesis.getVoices();
}

function selectVoiceForLanguage(langCode) {
    const voices = state.voices.length > 0 ? state.voices : window.speechSynthesis.getVoices();
    const targetPrimary = langCode === "ar" ? "ar-eg" : "en-us";
    const targetPrefix = langCode === "ar" ? "ar" : "en";

    for (let i = 0; i < voices.length; i += 1) {
        if (voices[i].lang && voices[i].lang.toLowerCase() === targetPrimary) {
            return voices[i];
        }
    }

    for (let i = 0; i < voices.length; i += 1) {
        if (voices[i].lang && voices[i].lang.toLowerCase().startsWith(targetPrefix)) {
            return voices[i];
        }
    }

    return null;
}

function speakText(text) {
    const trimmed = (text || "").trim();
    if (!trimmed || !("speechSynthesis" in window)) {
        return;
    }

    const langCode = elements.languageSelect.value;
    const utterance = new SpeechSynthesisUtterance(trimmed);
    const chosenVoice = selectVoiceForLanguage(langCode);

    if (chosenVoice) {
        utterance.voice = chosenVoice;
        utterance.lang = chosenVoice.lang;
    } else {
        utterance.lang = langCode === "ar" ? "ar-EG" : "en-US";
    }

    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
}

function insertSpaceAndMaybeSpeak() {
    const currentText = elements.sentenceOutput.value;
    if (!currentText || currentText.endsWith(" ")) {
        return;
    }

    const completedWord = extractCurrentWord(currentText);
    elements.sentenceOutput.value = `${currentText} `;
    refreshCurrentWordPreview();

    if (elements.autoSpeakToggle.checked && completedWord.length > 0) {
        speakText(completedWord);
    }
}

function deleteLastCharacter() {
    const currentText = elements.sentenceOutput.value;
    if (currentText.length === 0) {
        return;
    }

    elements.sentenceOutput.value = currentText.slice(0, -1);
    refreshCurrentWordPreview();
}

function commitRecognizedClass(rawClass) {
    const normalized = (rawClass || "").trim();
    if (!normalized) {
        return;
    }

    const lower = normalized.toLowerCase();
    if (lower === "nothing") {
        return;
    }

    if (lower === "space") {
        insertSpaceAndMaybeSpeak();
        return;
    }

    if (lower === "del" || lower === "delete") {
        deleteLastCharacter();
        return;
    }

    elements.sentenceOutput.value += normalized;
    refreshCurrentWordPreview();
}

async function initializeSignalR() {
    if (typeof signalR === "undefined") {
        setHubBadge("SignalR: Missing Client", "status-pill-error");
        return;
    }

    const connection = new signalR.HubConnectionBuilder()
        .withUrl("/signHub")
        .withAutomaticReconnect()
        .build();

    connection.onreconnecting(() => {
        state.isHubConnected = false;
        setHubBadge("SignalR: Reconnecting", "status-pill-warn");
    });

    connection.onreconnected(() => {
        state.isHubConnected = true;
        setHubBadge("SignalR: Connected", "status-pill-ok");
    });

    connection.onclose(() => {
        state.isHubConnected = false;
        setHubBadge("SignalR: Disconnected", "status-pill-error");
    });

    state.hubConnection = connection;

    try {
        await connection.start();
        state.isHubConnected = true;
        setHubBadge("SignalR: Connected", "status-pill-ok");
    } catch {
        state.isHubConnected = false;
        setHubBadge("SignalR: Offline", "status-pill-error");
        showStatusMessage("Unable to connect to SignalR hub at /signHub.");
    }
}

async function ensureHandLandmarker() {
    if (state.handLandmarker) {
        return state.handLandmarker;
    }

    showStatusMessage("Loading MediaPipe HandLandmarker model...");
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    state.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: HAND_LANDMARKER_MODEL_URL,
            delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 1
    });

    updateActiveModelUI();
    return state.handLandmarker;
}

function computeHandBoundingBox(landmarks, frameWidth, frameHeight) {
    let minX = frameWidth;
    let minY = frameHeight;
    let maxX = 0;
    let maxY = 0;

    for (let i = 0; i < landmarks.length; i += 1) {
        const px = landmarks[i].x * frameWidth;
        const py = landmarks[i].y * frameHeight;

        if (px < minX) {
            minX = px;
        }
        if (py < minY) {
            minY = py;
        }
        if (px > maxX) {
            maxX = px;
        }
        if (py > maxY) {
            maxY = py;
        }
    }

    const boxWidth = maxX - minX;
    const boxHeight = maxY - minY;
    const marginX = boxWidth * MARGIN_RATIO;
    const marginY = boxHeight * MARGIN_RATIO;

    const x1 = Math.max(0, Math.floor(minX - marginX));
    const y1 = Math.max(0, Math.floor(minY - marginY));
    const x2 = Math.min(frameWidth, Math.ceil(maxX + marginX));
    const y2 = Math.min(frameHeight, Math.ceil(maxY + marginY));

    return {
        x: x1,
        y: y1,
        width: Math.max(1, x2 - x1),
        height: Math.max(1, y2 - y1)
    };
}

function drawHandOverlay(box, landmarks, frameWidth, frameHeight) {
    overlayCtx.clearRect(0, 0, frameWidth, frameHeight);

    overlayCtx.strokeStyle = "#38bdf8";
    overlayCtx.lineWidth = 3;
    overlayCtx.strokeRect(box.x, box.y, box.width, box.height);

    overlayCtx.fillStyle = "#10b981";
    for (let i = 0; i < landmarks.length; i += 1) {
        const px = landmarks[i].x * frameWidth;
        const py = landmarks[i].y * frameHeight;
        overlayCtx.beginPath();
        overlayCtx.arc(px, py, 3.5, 0, Math.PI * 2);
        overlayCtx.fill();
    }
}

function renderSquarePaddedCrop(box) {
    cropCtx.fillStyle = "#000000";
    cropCtx.fillRect(0, 0, CROP_SIZE, CROP_SIZE);

    const longestSide = Math.max(box.width, box.height);
    const scale = CROP_SIZE / longestSide;
    const destWidth = box.width * scale;
    const destHeight = box.height * scale;
    const destX = (CROP_SIZE - destWidth) / 2;
    const destY = (CROP_SIZE - destHeight) / 2;

    cropCtx.drawImage(
        elements.video,
        box.x,
        box.y,
        box.width,
        box.height,
        destX,
        destY,
        destWidth,
        destHeight
    );
}

async function dispatchFrameForPrediction(nowMs) {
    if (!state.isHubConnected || !state.hubConnection || state.isPredictionInFlight) {
        return;
    }

    if (!isActiveModelLoaded()) {
        return;
    }

    if ((nowMs - state.lastInferenceSentTime) < INFERENCE_INTERVAL_MS) {
        return;
    }

    state.isPredictionInFlight = true;
    state.lastInferenceSentTime = nowMs;

    const lang = elements.languageSelect.value;
    const mode = elements.modelSelect.value;
    const jpegDataUrl = elements.cropCanvas.toDataURL("image/jpeg", 0.9);

    try {
        const result = await state.hubConnection.invoke("PredictFrame", jpegDataUrl, lang, mode);
        if (!state.isCameraRunning) {
            return;
        }

        if (!result.isModelLoaded) {
            showStatusMessage(result.errorMessage || `Model '${result.modelKey}' is not loaded.`);
            updateTelemetry("-", 0, 0);
            updateStabilityUI(null, 0);
            return;
        }

        if (result.errorMessage) {
            showStatusMessage(result.errorMessage);
            return;
        }

        showStatusMessage("");
        updateTelemetry(result.letter, result.confidence, result.inferenceMs);

        const stabilization = stabilizer.processPrediction(result.letter, result.confidence, performance.now());
        updateStabilityUI(stabilization.candidate, stabilization.progress);

        if (stabilization.committed) {
            commitRecognizedClass(stabilization.committed);
        }
    } catch {
        if (state.isCameraRunning) {
            showStatusMessage("Prediction request failed. Check SignalR connection.");
        }
    } finally {
        state.isPredictionInFlight = false;
    }
}

function updateFpsCounter(nowMs) {
    state.fpsFrameCount += 1;
    const elapsed = nowMs - state.fpsWindowStart;
    if (elapsed >= 500) {
        const fps = Math.round((state.fpsFrameCount * 1000) / elapsed);
        elements.fpsValue.textContent = String(fps);
        state.fpsFrameCount = 0;
        state.fpsWindowStart = nowMs;
    }
}

function processVideoFrame() {
    if (!state.isCameraRunning) {
        return;
    }

    const nowMs = performance.now();
    const video = elements.video;

    if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0 && video.currentTime !== state.lastVideoTime) {
        state.lastVideoTime = video.currentTime;
        updateFpsCounter(nowMs);

        if (elements.overlayCanvas.width !== video.videoWidth || elements.overlayCanvas.height !== video.videoHeight) {
            elements.overlayCanvas.width = video.videoWidth;
            elements.overlayCanvas.height = video.videoHeight;
        }

        const detection = state.handLandmarker.detectForVideo(video, nowMs);
        const hasHand = Boolean(detection.landmarks && detection.landmarks.length > 0);

        if (hasHand) {
            stabilizer.markHandPresent();
            setHandBadge("Hand Detected", "status-pill-ok");

            const landmarks = detection.landmarks[0];
            const box = computeHandBoundingBox(landmarks, video.videoWidth, video.videoHeight);
            drawHandOverlay(box, landmarks, video.videoWidth, video.videoHeight);
            renderSquarePaddedCrop(box);
            dispatchFrameForPrediction(nowMs);
        } else {
            overlayCtx.clearRect(0, 0, elements.overlayCanvas.width, elements.overlayCanvas.height);
            setHandBadge("No Hand", "status-pill-warn");
            updateTelemetry("-", 0, 0);
            updateStabilityUI(null, 0);

            const hasActiveWord = extractCurrentWord(elements.sentenceOutput.value).length > 0;
            const autoSpaceEnabled = !elements.autoSpaceToggle || elements.autoSpaceToggle.checked;
            const shouldInsertSpace = stabilizer.processNoHand(nowMs, autoSpaceEnabled && hasActiveWord);
            if (shouldInsertSpace) {
                insertSpaceAndMaybeSpeak();
            }
        }
    }

    state.animationFrameId = window.requestAnimationFrame(processVideoFrame);
}

async function startCamera() {
    elements.cameraToggleBtn.disabled = true;

    try {
        await ensureHandLandmarker();

        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 1280 },
                height: { ideal: 720 },
                facingMode: "user"
            },
            audio: false
        });

        state.mediaStream = stream;
        elements.video.srcObject = stream;
        await elements.video.play();

        state.isCameraRunning = true;
        state.lastVideoTime = -1;
        state.fpsFrameCount = 0;
        state.fpsWindowStart = performance.now();
        stabilizer.reset();

        elements.cameraPlaceholder.classList.add("d-none");
        elements.cameraLiveDot.classList.add("active");
        elements.cameraToggleBtn.textContent = "Stop Camera";
        elements.cameraToggleBtn.classList.remove("btn-primary");
        elements.cameraToggleBtn.classList.add("btn-danger");
        setHandBadge("Searching...", "status-pill-warn");

        state.animationFrameId = window.requestAnimationFrame(processVideoFrame);
    } catch {
        stopCamera();
        showStatusMessage("Unable to access webcam or initialize MediaPipe HandLandmarker.");
    } finally {
        elements.cameraToggleBtn.disabled = false;
    }
}

function stopCamera() {
    state.isCameraRunning = false;
    state.isPredictionInFlight = false;

    if (state.animationFrameId !== null) {
        window.cancelAnimationFrame(state.animationFrameId);
        state.animationFrameId = null;
    }

    if (state.mediaStream) {
        const tracks = state.mediaStream.getTracks();
        for (let i = 0; i < tracks.length; i += 1) {
            tracks[i].stop();
        }
        state.mediaStream = null;
    }

    elements.video.srcObject = null;
    overlayCtx.clearRect(0, 0, elements.overlayCanvas.width, elements.overlayCanvas.height);
    stabilizer.reset();

    elements.cameraPlaceholder.classList.remove("d-none");
    elements.cameraLiveDot.classList.remove("active");
    elements.cameraToggleBtn.textContent = "Start Camera";
    elements.cameraToggleBtn.classList.remove("btn-danger");
    elements.cameraToggleBtn.classList.add("btn-primary");
    elements.fpsValue.textContent = "0";
    setHandBadge("Camera Off", "status-pill-muted");
    updateTelemetry("-", 0, 0);
    updateStabilityUI(null, 0);
}

function selectInitialAvailableModel() {
    const keys = ["ar_scratch", "ar_finetuned", "en_scratch", "en_finetuned"];
    for (let i = 0; i < keys.length; i += 1) {
        const key = keys[i];
        if (state.modelAvailability[key]) {
            const parts = key.split("_");
            elements.languageSelect.value = parts[0];
            elements.modelSelect.value = parts[1];
            return;
        }
    }
}

function bindEvents() {
    elements.cameraToggleBtn.addEventListener("click", () => {
        if (state.isCameraRunning) {
            stopCamera();
        } else {
            startCamera();
        }
    });

    elements.languageSelect.addEventListener("change", () => {
        stabilizer.reset();
        updateStabilityUI(null, 0);
        updateActiveModelUI();
    });

    elements.modelSelect.addEventListener("change", () => {
        stabilizer.reset();
        updateStabilityUI(null, 0);
        updateActiveModelUI();
    });

    elements.confidenceSlider.addEventListener("input", () => {
        const value = parseFloat(elements.confidenceSlider.value);
        elements.confidenceThresholdValue.textContent = value.toFixed(2);
        stabilizer.updateConfig(value, parseInt(elements.stabilitySlider.value, 10));
    });

    elements.stabilitySlider.addEventListener("input", () => {
        const value = parseInt(elements.stabilitySlider.value, 10);
        elements.stabilityFramesValue.textContent = String(value);
        stabilizer.updateConfig(parseFloat(elements.confidenceSlider.value), value);
    });

    if (elements.autoSpaceToggle) {
        elements.autoSpaceToggle.addEventListener("change", () => {
            stabilizer.noHandStartTime = null;
        });
    }

    elements.sentenceOutput.addEventListener("input", () => {
        refreshCurrentWordPreview();
    });

    elements.speakBtn.addEventListener("click", () => {
        speakText(elements.sentenceOutput.value);
    });

    elements.spaceBtn.addEventListener("click", () => {
        insertSpaceAndMaybeSpeak();
    });

    elements.deleteBtn.addEventListener("click", () => {
        deleteLastCharacter();
    });

    elements.clearBtn.addEventListener("click", () => {
        elements.sentenceOutput.value = "";
        stabilizer.reset();
        refreshCurrentWordPreview();
        updateStabilityUI(null, 0);
        if ("speechSynthesis" in window) {
            window.speechSynthesis.cancel();
        }
    });

    if ("speechSynthesis" in window) {
        loadSpeechVoices();
        window.speechSynthesis.addEventListener("voiceschanged", loadSpeechVoices);
    }

    window.addEventListener("beforeunload", () => {
        stopCamera();
    });
}

selectInitialAvailableModel();
updateActiveModelUI();
refreshCurrentWordPreview();
bindEvents();
initializeSignalR();
