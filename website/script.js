const camera = document.getElementById('camera');
const showButton = document.getElementById('show-camera');
const canvas = document.getElementById('overlay');
const context = canvas.getContext('2d');
const statusText = document.getElementById('status');
const emotionResults = document.getElementById('emotion-results');

const classLabels = ['angry', 'contempt', 'disgust', 'fear', 'happy', 'natural', 'sad', 'sleepy', 'surprised']
const modelPath = './best.onnx';
const modelSize = 640;
const confidenceThreshold = 0.45;
const iouThreshold = 0.45;

let stream = null;
let isCameraOn = false;
let session = null;

const tempCanvas = document.createElement('canvas');
tempCanvas.width = modelSize;
tempCanvas.height = modelSize;
const tempCtx = tempCanvas.getContext('2d');

async function loadModel() {
    try {
        session = await ort.InferenceSession.create(modelPath);
        statusText.textContent = 'Model loaded. Click "Show Camera" to start.';
        showButton.disabled = false;
    } catch (error) {
        statusText.textContent = 'Error loading model.';
        console.error('Error loading model: ', error);
    }
}


async function toggleCamera() {
    if (!isCameraOn) {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            camera.srcObject = stream;
            camera.onloadedmetadata = () => {
                canvas.width = camera.videoWidth;
                canvas.height = camera.videoHeight;
                showButton.textContent = 'Stop Camera';
                isCameraOn = true;
                statusText.textContent = 'Camera is on. Processing frames...';
                detectFrame();
            };
        } catch (error) {
            console.error('Error accessing camera: ', error);
        }
    } else {
        try {
            stream.getTracks().forEach((track) => track.stop());
            camera.srcObject = null;
            context.clearRect(0, 0, canvas.width, canvas.height);
            showButton.textContent = 'Show Camera';
            isCameraOn = false;
            statusText.textContent = 'Camera is off.';
            emotionResults.textContent = 'Detected: -';
        } catch (error) {
            console.error('Error stopping camera: ', error);
        }
    }
}

async function detectFrame() {
    if (!isCameraOn || !session) return;

    tempCtx.drawImage(camera, 0, 0, modelSize, modelSize);
    const imageData = tempCtx.getImageData(0, 0, modelSize, modelSize);
    const floatData = new Float32Array(modelSize * modelSize * 3);

    for (let i = 0; i < modelSize * modelSize; i++) {
        floatData[i] = imageData.data[i * 4] / 255.0;
        floatData[i + modelSize * modelSize] = imageData.data[i * 4 + 1] / 255.0;
        floatData[i + 2 * modelSize * modelSize] = imageData.data[i * 4 + 2] / 255.0;
    }

    const inputTensor = new ort.Tensor('float32', floatData, [1, 3, modelSize, modelSize]);
    const results = await session.run({ [session.inputNames[0]]: inputTensor });
    const output = results[session.outputNames[0]].data;

    const boxes = parseDetections(output);
    drawBoxes(boxes);

    requestAnimationFrame(detectFrame);
}

function parseDetections(output) {
    const numAnchors = 8400;
    const numClasses = classLabels.length;
    const scaleX = camera.videoWidth / modelSize;
    const scaleY = camera.videoHeight / modelSize;
    let candidates = [];

    for (let i = 0; i < numAnchors; i++) {
        let maxScore = 0;
        let classIndex = -1;
        for (let c=0; c< numClasses; c++) {
            const score = output[(4+c) * numAnchors + i];
            if (score > maxScore) {
                maxScore = score;
                classIndex = c;
            }
        }
        if (maxScore > confidenceThreshold) {
            const cx = output[0 * numAnchors + i] * scaleX;
            const cy = output[1 * numAnchors + i] * scaleY;
            const w = output[2 * numAnchors + i] * scaleX;
            const h = output[3 * numAnchors + i] * scaleY;

            candidates.push({
                x: cx - w / 2,
                y: cy - h / 2,
                width: w,
                height: h,
                score: maxScore,
                class: classLabels[classIndex]
            });
        }
    }

    candidates.sort((a, b) => b.score - a.score);
    const finalBoxes = [];
    while (candidates.length > 0) {
        const best = candidates.shift();
        finalBoxes.push(best);
        candidates = candidates.filter(box => iou(best, box) < iouThreshold);
    }
    return finalBoxes;
}

function iou(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.width, b.x + b.width);
    const y2 = Math.min(a.y + a.height, b.y + b.height);
    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return intersection / (a.width * a.height + b.width * b.height - intersection);
}

function drawBoxes(boxes) {
    context.clearRect(0, 0, canvas.width, canvas.height);
    
    if (boxes.length > 0) {
        const topBox = boxes[0];
        const label = topBox.class.charAt(0).toUpperCase() + topBox.class.slice(1);
        emotionResults.textContent = `${label} — ${(topBox.score * 100).toFixed(0)}%`;
    } else {
        emotionResults.textContent = 'No face detected';
    }

    boxes.forEach(box => {
        context.strokeStyle = 'blue';
        context.lineWidth = 3;
        context.strokeRect(box.x, box.y, box.width, box.height);

        const text = `${box.class} (${(box.score * 100).toFixed(0)}%)`;
        context.font = '16px Arial';
        const textWidth = context.measureText(text).width;

        context.fillStyle = 'blue';
        context.fillRect(box.x, box.y - 24, textWidth + 10, 24);
        context.fillStyle = 'white';
        context.fillText(text, box.x + 5, box.y - 6);
    });
}

showButton.addEventListener('click', toggleCamera);
loadModel();