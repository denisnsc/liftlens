# Third-Party Licenses & Model Notices

The **LiftLens** application source code in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)).

LiftLens **does not bundle neural network weights inside the repository or APK**. Instead, the app downloads a one-time FP16 ONNX model pack at runtime for local offline inference. Those downloaded model weights and third-party libraries remain subject to their respective upstream licenses below — **they are NOT covered by LiftLens's MIT source license**.

---

## Downloaded FP16 ONNX Model Pack

### 1. NLF-S v0.2.2 & NLF-L v0.3.2 3D Pose & Surface Models (`nlf_s_21pt_fp16.onnx`, `nlf_l_21pt_fp16.onnx`)
- **Upstream:** István Sárándi & Gerard Pons-Moll, *Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation* (NeurIPS 2024) — https://github.com/isarandi/nlf
- **Upstream Code License:** MIT License
- **Pretrained Model Weights License:** **Non-Commercial Research Use Only** (per upstream `isarandi/nlf` release terms).
- **Body Model Notice (SMPL / SMPL-X):** The exported 21-point ONNX heads incorporate canonical joint/vertex weights derived from the pretrained NLF-S / NLF-L checkpoints, which include **SMPL** and **SMPL-X** parametric body model mappings owned by the Max Planck Society (strictly **non-commercial research / personal / educational use** unless a separate commercial license is obtained from Max Planck Innovation / Meshcapade).
- **Important:** Do **not** use the pretrained `nlf_s_21pt_fp16.onnx` or `nlf_l_21pt_fp16.onnx` weights in a commercial product without securing appropriate upstream rights or swapping in a commercially licensed pose model.

### 2. RF-DETR Near-Plate Barbell Detector (`plate_320_fp16.onnx`)
- **Upstream:** https://huggingface.co/ds-hub-sochi/barbell-near-plate-rfdetr
- **License:** **Apache License 2.0** (https://www.apache.org/licenses/LICENSE-2.0)
- **Modification Notice:** FP32 `Conv`/`Gemm`/`MatMul` weight initializers are cast to IEEE-754 FP16 via `tools/export_nlf_onnx.py` with `Cast` nodes back to FP32 for mobile download size reduction.

### 3. YOLOX-tiny Person Detector (`yolox_tiny_person_fp16.onnx`)
- **Upstream:** OpenMMLab MMPose / Megvii YOLOX (`yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx`) — https://github.com/open-mmlab/mmpose
- **Code & Model License:** **Apache License 2.0** (https://www.apache.org/licenses/LICENSE-2.0)
- **Modification Notice:** FP32 weight initializers are cast to FP16 via `tools/export_nlf_onnx.py`.

---

## Core Runtime Libraries

- **ONNX Runtime Android with Qualcomm QNN Execution Provider** (`com.microsoft.onnxruntime:onnxruntime-android-qnn`) — Copyright (c) Microsoft Corporation & Qualcomm Technologies, Inc. (QAIRT runtime libraries redistributed under Qualcomm's QNN runtime terms alongside ONNX Runtime's **MIT License**)
- **AndroidX, Jetpack Compose & Media3 ExoPlayer** — Copyright (c) The Android Open Source Project — **Apache License 2.0**
- **Kotlin & kotlinx.coroutines** — Copyright (c) JetBrains s.r.o. — **Apache License 2.0**
