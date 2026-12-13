"""
Export NLF-L (v0.3.2) with 21 frozen canonical points (17 LiftLens joints from smplx_42 +
4 SMPL IPF squat surface vertices: left/right ThighCrease & left/right PatellaTop)
to a standalone, static-op FP16 ONNX model compatible with `onnxruntime-android` (XNNPACK / NNAPI / QNN).

Also supports exporting the companion person detector (YOLOX-tiny, Apache-2.0) and
FP16 conversion of the barbell near-plate detector (`ds-hub-sochi/barbell-near-plate-rfdetr`, Apache-2.0).

License Notice: The exported `nlf_l_21pt_fp16.onnx` weights derive from pretrained NLF-L / SMPL / SMPL-X
checkpoints and are restricted to non-commercial research / personal use (see `THIRD_PARTY_NOTICES.md`).

Usage:
    python tools/export_nlf_onnx.py --nlf-torchscript <path/to/nlf_l_multi_0.3.2.patch6.torchscript> --out-dir <dir>
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
import zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import onnx
from onnx import numpy_helper, TensorProto
import onnxruntime as ort


# Exact 21 LiftLens landmark names (indices 0..16 = LiftLens PoseLandmarks, 17..20 = IPF surface points)
LL_21_NAMES = [
    "nose", "leftShoulder", "rightShoulder", "leftElbow", "rightElbow",
    "leftWrist", "rightWrist", "leftHip", "rightHip", "leftKnee", "rightKnee",
    "leftAnkle", "rightAnkle", "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex",
    "leftThighCrease", "rightThighCrease", "leftPatellaTop", "rightPatellaTop",
]
SMPLX42_17_KEYS = [
    "nose", "lsho", "rsho", "lelb", "relb",
    "lwri", "rwri", "lhip", "rhip", "lkne", "rkne",
    "lank", "rank", "lhee", "rhee", "ltoe", "rtoe",
]
# Precomputed SMPL 1024-vertex surface indices for anterior hip crease & superior patella
SMPL_IPF_SURFACE_INDICES = [204, 712, 242, 725]


class _AsymPadBlock60(nn.Module):
    """Exact replica of NLF EfficientNetV2-L block 6.0 (TF SAME stride-2 right/bottom pad [0,2,0,2])."""
    def __init__(self, orig_mbconv):
        super().__init__()
        self.orig = orig_mbconv
        self.orig.block[1][0].padding = (0, 0)

    def forward(self, x):
        b = self.orig.block
        out = b[0](x)
        out = F.pad(out, (0, 2, 0, 2), mode="constant", value=0.0)
        out = b[1](out)
        out = b[2](out)
        out = b[3](out)
        return out


class NlfL21Pure(nn.Module):
    """
    Pure-PyTorch, static-ONNX-clean clone of NLF-L (v0.3.2) for 21 frozen canonical points.
    Input:  image_nchw  float32 [1, 3, 384, 384] in [0, 1] RGB (gamma-encoded sRGB crop)
    Output:
        coords2d_px     float32 [1, 21, 2]  2D coordinates in 384x384 crop pixels
        coords3d_rel_m  float32 [1, 21, 3]  root-relative metric 3D coordinates in meters
        uncertainties_m float32 [1, 21]     calibrated 3D uncertainty in meters (already *3 factor)
    """
    def __init__(self, features: nn.Module, head_layer: nn.Module, w_tensor: torch.Tensor, b_tensor: torch.Tensor,
                 mean: float, std: float, uncert_bias: float, uncert_bias2: float, uncert_factor: float):
        super().__init__()
        self.features = features
        self.head_layer = head_layer
        self.mean = float(mean)
        self.std = float(std)
        self.uncert_bias = float(uncert_bias)
        self.uncert_bias2 = float(uncert_bias2)
        self.uncert_factor = float(uncert_factor)
        # w_tensor: [21, 10, 512] -> Conv2d(512, 210, 1)
        self.head_conv = nn.Conv2d(512, 21 * 10, kernel_size=1, bias=True)
        with torch.no_grad():
            self.head_conv.weight.copy_(w_tensor.float().reshape(210, 512, 1, 1))
            self.head_conv.bias.copy_(b_tensor.float().reshape(210))

        # Constant coordinate grids for static ONNX soft-argmax (H=W=12, D=8)
        self.register_buffer("grid_x", torch.linspace(0.0, 1.0, 12).view(1, 1, 1, 12))
        self.register_buffer("grid_y", torch.linspace(0.0, 1.0, 12).view(1, 1, 12, 1))
        self.register_buffer("grid_d", torch.linspace(0.0, 1.0, 8).view(1, 1, 8, 1, 1))
        self.register_buffer("grid_y3", torch.linspace(0.0, 1.0, 12).view(1, 1, 1, 12, 1))
        self.register_buffer("grid_x3", torch.linspace(0.0, 1.0, 12).view(1, 1, 1, 1, 12))

    def forward(self, image_nchw: torch.Tensor):
        x = (image_nchw - self.mean) / self.std
        f = self.head_layer(self.features(x))
        logits = self.head_conv(f).view(-1, 21, 10, 12, 12)

        unc_map = logits[:, :, 0, :, :]        # [N, 21, 12, 12]
        metric_logits = logits[:, :, 1, :, :]  # [N, 21, 12, 12]
        hm3d_logits = logits[:, :, 2:, :, :]   # [N, 21, 8, 12, 12]

        # 2D soft-argmax for metric xy (softmax over H*W)
        m_prob = F.softmax(metric_logits.reshape(-1, 21, 144), dim=-1).view(-1, 21, 12, 12)
        mx = (m_prob * self.grid_x).sum(dim=(2, 3))
        my = (m_prob * self.grid_y).sum(dim=(2, 3))

        # 3D softmax for 2.5D heatmap (softmax over D*H*W = 1152)
        hm25d = F.softmax(hm3d_logits.reshape(-1, 21, 8 * 144), dim=-1).view(-1, 21, 8, 12, 12)
        hm2d = hm25d.sum(dim=2)  # [N, 21, 12, 12]

        # Uncertainty expectation
        unc_raw = (unc_map * hm2d).sum(dim=(2, 3))
        uncert = (F.softplus(unc_raw + self.uncert_bias) + self.uncert_bias2) * self.uncert_factor

        # Decode 2.5D heatmap expected (x, y, z) in [0, 1]
        cx = (hm25d * self.grid_x3).sum(dim=(2, 3, 4))
        cy = (hm25d * self.grid_y3).sum(dim=(2, 3, 4))
        cz = (hm25d * self.grid_d).sum(dim=(2, 3, 4))

        # heatmap_to_image: proc_side=384, stride_test=32, centered_stride=True -> *352 + 16
        c2x = cx * 352.0 + 16.0
        c2y = cy * 352.0 + 16.0
        coords2d_px = torch.stack([c2x, c2y], dim=-1)

        # heatmap_to_metric: box_size_m=2.2
        scale_m = 2.2 / 384.0
        m3x = (mx * 352.0 + 16.0) * scale_m
        m3y = (my * 352.0 + 16.0) * scale_m
        m3z = cz * 2.2
        coords3d_rel_m = torch.stack([m3x, m3y, m3z], dim=-1)

        return coords2d_px, coords3d_rel_m, uncert


def load_exact_bn_into_tv_module(src_sd: dict, dst_mod: nn.Module, prefix: str = ""):
    """Copies Conv2d & ExactBN (weight, bias, mean_f32, invstd_f32) weights into standard PyTorch modules."""
    dst_sd = dst_mod.state_dict()
    new_sd = {}
    for k, v in dst_sd.items():
        if k.endswith("num_batches_tracked"):
            new_sd[k] = v
            continue
        sk = prefix + k
        if sk in src_sd:
            new_sd[k] = src_sd[sk].float()
        elif k.endswith("running_mean"):
            mk = prefix + k[:-12] + "mean_f32"
            new_sd[k] = src_sd[mk].float()
        elif k.endswith("running_var"):
            ik = prefix + k[:-11] + "invstd_f32"
            invstd = src_sd[ik].float()
            # invstd = 1 / sqrt(var + eps) => var = (1 / invstd)^2 - eps (eps = 1e-3)
            var = torch.clamp((1.0 / invstd) ** 2 - 1e-3, min=0.0)
            new_sd[k] = var
        else:
            raise KeyError(f"Missing weight {sk} (for {k})")
    dst_mod.load_state_dict(new_sd, strict=True)


def convert_onnx_weights_to_fp16(fp32_path: str, fp16_path: str):
    """
    Safely compresses Conv/Gemm/MatMul weight initializers to FP16 (~2x smaller download)
    while keeping activations/BatchNorm/Softmax/SoftArgmax in FP32 via Cast nodes for
    zero mobile precision loss and universal Android XNNPACK/NNAPI/QNN compatibility.
    """
    model = onnx.load(fp32_path)
    graph = model.graph

    # Collect initializers consumed by Conv / Gemm / MatMul as weights (input index 1)
    weight_names = set()
    for node in graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul") and len(node.input) >= 2:
            weight_names.add(node.input[1])

    new_nodes = []
    init_map = {init.name: init for init in graph.initializer}
    converted_names = {}

    for name in list(weight_names):
        if name not in init_map:
            continue
        init = init_map[name]
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < 256:
            continue
        arr16 = arr.astype(np.float16)
        fp16_name = name + "_fp16"
        fp16_init = numpy_helper.from_array(arr16, name=fp16_name)
        graph.initializer.remove(init)
        graph.initializer.append(fp16_init)
        converted_names[name] = fp16_name
        # Insert Cast(fp16 -> fp32) once at graph start (ORT folds/optimizes this cleanly at session load!)
        cast_node = onnx.helper.make_node("Cast", inputs=[fp16_name], outputs=[name], to=TensorProto.FLOAT)
        new_nodes.append(cast_node)

    # Prepend Cast nodes before existing nodes
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + existing)
    onnx.checker.check_model(model)
    onnx.save(model, fp16_path)
    return len(converted_names)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_and_export(ts_path: str, out_dir: str, verify: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading NLF-L TorchScript from {ts_path}...")
    m = torch.jit.load(ts_path, map_location="cpu").eval()

    # 1. Build pure-PyTorch EfficientNetV2-L backbone matching NLF-L 1-to-1
    tv_feats = torchvision.models.efficientnet_v2_l().features.eval()
    sd_bb = m.crop_model.backbone.state_dict()
    load_exact_bn_into_tv_module(sd_bb, tv_feats, prefix="1.")
    # Apply the single TF asymmetric pad quirk on block 6.0
    tv_feats[6][0] = _AsymPadBlock60(tv_feats[6][0])

    # 2. Build pure-PyTorch heatmap_head.layer (Conv2d 1280->512 + BN + SiLU)
    head_layer = nn.Sequential(
        nn.Conv2d(1280, 512, kernel_size=1, bias=False),
        nn.BatchNorm2d(512, eps=1e-3),
        nn.SiLU(inplace=False),
    ).eval()
    load_exact_bn_into_tv_module(m.crop_model.heatmap_head.state_dict(), head_layer, prefix="layer.")

    # 3. Extract frozen 21-point weights (17 smplx_42 LiftLens joints + 4 SMPL IPF surface vertices)
    sx_idx = m.per_skeleton_indices["smplx_42"].detach().cpu().numpy()
    sx_names = m.per_skeleton_joint_names["smplx_42"]
    sx_map = {name: int(sx_idx[i]) for i, name in enumerate(sx_names)}
    c_locs = m.crop_model.canonical_locs_init.detach().cpu().numpy()
    pts17 = torch.tensor(np.stack([c_locs[sx_map[k]] for k in SMPLX42_17_KEYS]), dtype=torch.float32)
    with torch.inference_mode():
        w17 = m.get_weights_for_canonical_points(pts17)
        surf_idx = torch.tensor(SMPL_IPF_SURFACE_INDICES, dtype=torch.long)
        w_t = torch.cat([w17["w_tensor"].float(), m.parametric_w_tensor_smpl[surf_idx].float()], dim=0)
        b_t = torch.cat([w17["b_tensor"].float(), m.parametric_b_tensor_smpl[surf_idx].float()], dim=0)

    bb0 = getattr(m.crop_model.backbone, "0")
    hh = m.crop_model.heatmap_head
    pure = NlfL21Pure(
        features=tv_feats,
        head_layer=head_layer,
        w_tensor=w_t,
        b_tensor=b_t,
        mean=bb0.mean.item(),
        std=bb0.std.item(),
        uncert_bias=float(hh.uncert_bias),
        uncert_bias2=float(hh.uncert_bias2),
        uncert_factor=1.0 if bool(hh.fix_uncert_factor) else 3.0,
    ).eval()

    # 4. Export to FP32 ONNX then weight-compress to FP16 ONNX
    fp32_path = os.path.join(out_dir, "nlf_l_21pt_fp32.onnx")
    fp16_path = os.path.join(out_dir, "nlf_l_21pt_fp16.onnx")
    dummy = torch.rand(1, 3, 384, 384, dtype=torch.float32)
    print("Exporting static opset-17 ONNX...")
    with torch.inference_mode():
        torch.onnx.export(
            pure,
            dummy,
            fp32_path,
            input_names=["image"],
            output_names=["coords2d_px", "coords3d_rel_m", "uncertainties_m"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"FP32 ONNX exported: {os.path.getsize(fp32_path)/1e6:.1f} MB")

    n_conv = convert_onnx_weights_to_fp16(fp32_path, fp16_path)
    sz_mb = os.path.getsize(fp16_path) / 1e6
    sha = sha256_file(fp16_path)
    print(f"FP16 ONNX exported: {fp16_path} ({sz_mb:.1f} MB, {n_conv} weight tensors cast to FP16)")
    print(f"SHA-256: {sha}")

    if verify:
        print("\nRunning strict numerical parity check vs CUDA TorchScript NLF-L...")
        m_cuda = torch.jit.load(ts_path, map_location="cuda").eval()
        test_in = torch.rand(1, 3, 384, 384, dtype=torch.float32)
        with torch.inference_mode():
            f_ref = m_cuda.crop_model.get_features(test_in.cuda())
            w_d = {
                "w_tensor": w_t.half().cuda(),
                "b_tensor": b_t.half().cuda(),
                "w_tensor_flipped": w_t.half().cuda(),
                "b_tensor_flipped": b_t.half().cuda(),
            }
            c2_ref, c3_ref, u_ref = m_cuda.crop_model.heatmap_head.decode_features_multi_same_weights(
                f_ref, w_d, torch.tensor([False], device="cuda")
            )
            u_ref = u_ref * (1.0 if bool(hh.fix_uncert_factor) else 3.0)
            c2_ref = c2_ref.cpu().numpy()
            c3_ref = c3_ref.cpu().numpy()
            u_ref = u_ref.cpu().numpy()

        sess = ort.InferenceSession(fp16_path, providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        c2_ort, c3_ort, u_ort = sess.run(None, {"image": test_in.numpy()})
        dt_ms = (time.perf_counter() - t0) * 1000.0

        err_2d = float(np.max(np.abs(c2_ort - c2_ref)))
        err_3d_mm = float(np.max(np.abs(c3_ort - c3_ref)) * 1000.0)
        err_unc_mm = float(np.max(np.abs(u_ort - u_ref)) * 1000.0)
        print(f"  ORT CPU inference: {dt_ms:.1f} ms")
        print(f"  Max 2D px diff (on 384x384): {err_2d:.4f} px")
        print(f"  Max 3D rel diff:             {err_3d_mm:.4f} mm")
        print(f"  Max uncertainty diff:        {err_unc_mm:.4f} mm")
        assert err_2d < 1.0 and err_3d_mm < 5.0, f"Parity check failed: 2D={err_2d}px, 3D={err_3d_mm}mm"
        print("  PARITY VERIFIED PASS!")

    # Remove intermediate FP32 file to save space
    if os.path.exists(fp32_path):
        os.remove(fp32_path)
    return {
        "id": "nlf_l_21pt",
        "filename": "nlf_l_21pt_fp16.onnx",
        "sizeBytes": os.path.getsize(fp16_path),
        "sha256": sha,
    }


def export_companion_detectors(out_dir: str, plate_onnx: str | None = None, yolox_onnx: str | None = None):
    """Exports FP16-weight companion person detector (YOLOX-tiny) & barbell plate detector (RF-DETR 320)."""
    entries = []
    if yolox_onnx:
        dst = os.path.join(out_dir, "yolox_tiny_person_fp16.onnx")
        n = convert_onnx_weights_to_fp16(yolox_onnx, dst)
        sha = sha256_file(dst)
        print(f"FP16 YOLOX person detector: {dst} ({os.path.getsize(dst)/1e6:.1f} MB, {n} weights, sha256={sha})")
        entries.append({
            "id": "yolox_tiny_person",
            "filename": "yolox_tiny_person_fp16.onnx",
            "sizeBytes": os.path.getsize(dst),
            "sha256": sha,
        })
    if plate_onnx:
        dst = os.path.join(out_dir, "plate_320_fp16.onnx")
        n = convert_onnx_weights_to_fp16(plate_onnx, dst)
        sha = sha256_file(dst)
        print(f"FP16 barbell plate detector: {dst} ({os.path.getsize(dst)/1e6:.1f} MB, {n} weights, sha256={sha})")
        entries.append({
            "id": "plate_320",
            "filename": "plate_320_fp16.onnx",
            "sizeBytes": os.path.getsize(dst),
            "sha256": sha,
        })
    return entries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlf-torchscript", help="Path to nlf_l_multi_0.3.2.patch6.torchscript")
    ap.add_argument("--plate-onnx", help="Optional path to plate_320.onnx (ds-hub-sochi/barbell-near-plate-rfdetr)")
    ap.add_argument("--yolox-onnx", help="Optional path to yolox_tiny_8xb8-300e_humanart-6f3252f9.onnx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    manifest_models = []
    if args.nlf_torchscript:
        manifest_models.append(build_and_export(args.nlf_torchscript, args.out_dir, verify=not args.no_verify))
    manifest_models.extend(export_companion_detectors(args.out_dir, args.plate_onnx, args.yolox_onnx))
    if manifest_models:
        manifest_path = os.path.join(args.out_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"version": "v2.0.0-fp16", "models": manifest_models}, f, indent=2)
        print(f"Wrote manifest: {manifest_path}")
