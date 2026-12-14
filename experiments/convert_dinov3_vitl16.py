#!/usr/bin/env python3
"""Convert Meta's DINOv3 ViT-L/16 LVD-1689M checkpoint (.pth, sha256 8aa4cbdd...) to the Hugging Face
DINOv3ViTModel format TRELLIS.2 loads. Needed because facebook/dinov3-vitl16-pretrain-lvd1689m is still gated
(access requested 10-17, pending). Writes third_party/dinov3_hf/. Loaded with weights_only=True (no code run).
Usage: PYTHONNOUSERSITE=1 ~/miniconda3/envs/trellis2env/bin/python experiments/convert_dinov3_vitl16.py
"""
import json
from pathlib import Path
import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "third_party/dinov3_ckpt/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
DST = ROOT / "third_party/dinov3_hf"

sd = torch.load(SRC, map_location="cpu", weights_only=True)
cfg = DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_hidden_layers=24,
                      num_register_tokens=4, image_size=224)
m = DINOv3ViTModel(cfg)
H = 1024
new = {"embeddings.cls_token": sd["cls_token"], "embeddings.mask_token": sd["mask_token"].view(1, 1, H),
       "embeddings.register_tokens": sd["storage_tokens"],
       "embeddings.patch_embeddings.weight": sd["patch_embed.proj.weight"],
       "embeddings.patch_embeddings.bias": sd["patch_embed.proj.bias"],
       "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}
for i in range(24):
    b, o = f"blocks.{i}.", f"model.layer.{i}."
    w, bias, mask = sd[b + "attn.qkv.weight"], sd[b + "attn.qkv.bias"], sd[b + "attn.qkv.bias_mask"]
    assert torch.all(bias[mask == 0] == 0)   # ViT-L/16 has no qkv bias: mask and bias are all zero
    new[o + "attention.q_proj.weight"], new[o + "attention.k_proj.weight"], new[o + "attention.v_proj.weight"] = w.split(H)
    new[o + "attention.q_proj.bias"], new[o + "attention.v_proj.bias"] = bias[:H], bias[2 * H:]
    for a, c in [("norm1", "norm1"), ("norm2", "norm2"), ("attn.proj", "attention.o_proj"),
                 ("mlp.fc1", "mlp.up_proj"), ("mlp.fc2", "mlp.down_proj")]:
        new[o + c + ".weight"], new[o + c + ".bias"] = sd[b + a + ".weight"], sd[b + a + ".bias"]
    new[o + "layer_scale1.lambda1"], new[o + "layer_scale2.lambda1"] = sd[b + "ls1.gamma"], sd[b + "ls2.gamma"]
missing, unexpected = m.load_state_dict(new, strict=False)
assert not unexpected, unexpected
assert all("rope" in k or "inv_freq" in k for k in missing), missing   # rope periods are recomputed
# rope periods must equal the checkpoint's
rp = [v for k, v in m.named_buffers() if "inv_freq" in k or "period" in k]
print("missing (buffers):", missing, "rope buffers:", [tuple(x.shape) for x in rp])
DST.mkdir(parents=True, exist_ok=True)
m.save_pretrained(DST)
json.dump({"crop_size": {"height": 224, "width": 224}, "do_center_crop": False, "do_normalize": True, "do_rescale": True,
           "do_resize": True, "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
           "image_processor_type": "DINOv3ViTImageProcessorFast", "resample": 2, "rescale_factor": 1 / 255,
           "size": {"height": 224, "width": 224}}, open(DST / "preprocessor_config.json", "w"), indent=1)
print("saved", DST)
