// Copyright 2023 The MediaPipe Authors.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//      http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import {
  FaceDetector,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";

const demosSection = document.getElementById("demos");

let faceDetector;
let runningMode = "IMAGE";

// Inisialisasi face detector
const initializefaceDetector = async () => {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
  );
  faceDetector = await FaceDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite`,
      delegate: "GPU"
    },
    runningMode: runningMode
  });
  demosSection.classList.remove("invisible");
};
initializefaceDetector();

/********************************************************************
 // Demo 1: Deteksi Wajah pada Gambar saat diklik
 ********************************************************************/

const imageContainers = document.getElementsByClassName("detectOnClick");

for (let imageContainer of imageContainers) {
  imageContainer.children[0].addEventListener("click", handleClick);
}

async function handleClick(event) {
  const highlighters = event.target.parentNode.getElementsByClassName("highlighter");
  while (highlighters[0]) {
    highlighters[0].parentNode.removeChild(highlighters[0]);
  }

  const infos = event.target.parentNode.getElementsByClassName("info");
  while (infos[0]) {
    infos[0].parentNode.removeChild(infos[0]);
  }
  const keyPoints = event.target.parentNode.getElementsByClassName("key-point");
  while (keyPoints[0]) {
    keyPoints[0].parentNode.removeChild(keyPoints[0]);
  }

  if (!faceDetector) {
    console.log("Wait for faceDetector to load before clicking");
    return;
  }

  if (runningMode === "VIDEO") {
    runningMode = "IMAGE";
    await faceDetector.setOptions({ runningMode: "IMAGE" });
  }

  // faceDetector.detect mengembalikan array hasil deteksi
  const detections = faceDetector.detect(event.target).detections;
  displayImageDetections(detections, event.target);
}

function displayImageDetections(detections, resultElement) {
  const ratio = resultElement.height / resultElement.naturalHeight;

  for (let detection of detections) {
    const p = document.createElement("p");
    p.setAttribute("class", "info");
    p.innerText =
      "Confidence: " +
      Math.round(parseFloat(detection.categories[0].score) * 100) +
      "% .";
    
    p.style.left = detection.boundingBox.originX * ratio + "px";
    p.style.top = (detection.boundingBox.originY * ratio - 30) + "px";
    p.style.width = (detection.boundingBox.width * ratio - 10) + "px";
    p.style.height = "20px";

    const highlighter = document.createElement("div");
    highlighter.setAttribute("class", "highlighter");
    highlighter.style.left = detection.boundingBox.originX * ratio + "px";
    highlighter.style.top = detection.boundingBox.originY * ratio + "px";
    highlighter.style.width = detection.boundingBox.width * ratio + "px";
    highlighter.style.height = detection.boundingBox.height * ratio + "px";

    resultElement.parentNode.appendChild(highlighter);
    resultElement.parentNode.appendChild(p);

    for (let keypoint of detection.keypoints) {
      const keypointEl = document.createElement("span");
      keypointEl.className = "key-point";
      keypointEl.style.top = `${keypoint.y * resultElement.height - 3}px`;
      keypointEl.style.left = `${keypoint.x * resultElement.width - 3}px`;
      resultElement.parentNode.appendChild(keypointEl);
    }
  }
}

/********************************************************************
 // Demo 2: Deteksi Wajah Real-time menggunakan Webcam
 ********************************************************************/

let video = document.getElementById("webcam");
const liveView = document.getElementById("liveView");
let enableWebcamButton;

const hasGetUserMedia = () => !!navigator.mediaDevices?.getUserMedia;

var children = [];

if (hasGetUserMedia()) {
  enableWebcamButton = document.getElementById("webcamButton");
  enableWebcamButton.addEventListener("click", enableCam);
} else {
  console.warn("getUserMedia() is not supported by your browser");
}

async function enableCam(event) {
  if (!faceDetector) {
    alert("Face Detector is still loading. Please try again..");
    return;
  }

  enableWebcamButton.classList.add("removed");

  const constraints = {
    video: true
  };

  navigator.mediaDevices
    .getUserMedia(constraints)
    .then(function (stream) {
      video.srcObject = stream;
      video.addEventListener("loadeddata", predictWebcam);
    })
    .catch((err) => {
      console.error(err);
    });
}

let lastVideoTime = -1;
async function predictWebcam() {
  if (runningMode === "IMAGE") {
    runningMode = "VIDEO";
    await faceDetector.setOptions({ runningMode: "VIDEO" });
  }
  let startTimeMs = performance.now();

  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const detections = faceDetector.detectForVideo(video, startTimeMs).detections;
    displayVideoDetections(detections);
  }

  window.requestAnimationFrame(predictWebcam);
}

function displayVideoDetections(detections) {
  for (let child of children) {
    liveView.removeChild(child);
  }
  children.splice(0);

  for (let detection of detections) {
    const p = document.createElement("p");
    p.innerText =
      "Confidence: " +
      Math.round(parseFloat(detection.categories[0].score) * 100) +
      "% .";
    
    // Logika Mirroring (Disesuaikan dengan lebar video)
    p.style.left = (video.offsetWidth - detection.boundingBox.width - detection.boundingBox.originX) + "px";
    p.style.top = (detection.boundingBox.originY - 30) + "px";
    p.style.width = (detection.boundingBox.width - 10) + "px";

    const highlighter = document.createElement("div");
    highlighter.setAttribute("class", "highlighter");
    highlighter.style.left = (video.offsetWidth - detection.boundingBox.width - detection.boundingBox.originX) + "px";
    highlighter.style.top = detection.boundingBox.originY + "px";
    highlighter.style.width = (detection.boundingBox.width - 10) + "px";
    highlighter.style.height = detection.boundingBox.height + "px";

    liveView.appendChild(highlighter);
    liveView.appendChild(p);

    children.push(highlighter);
    children.push(p);

    for (let keypoint of detection.keypoints) {
      const keypointEl = document.createElement("span");
      keypointEl.className = "key-point";
      keypointEl.style.top = `${keypoint.y * video.offsetHeight - 3}px`;
      keypointEl.style.left = `${video.offsetWidth - keypoint.x * video.offsetWidth - 3}px`;
      liveView.appendChild(keypointEl);
      children.push(keypointEl);
    }
  }
}