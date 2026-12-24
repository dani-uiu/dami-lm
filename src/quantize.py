"""Exportación int4 simétrica por grupos (plan, sección 8) y carga del archivo exportado.

Cada matriz W (salida x entrada; el embedding es vocab x d) se agrupa en bloques de `group` valores
consecutivos a lo largo de la dimensión de entrada. Por grupo: escala fp16 = max|w| / 7 y
q = round(w / escala) en [-8, 7]. Se guardan dos valores por byte (q + 8 en cada nibble).
Las normas RMSNorm se guardan en fp16 sin cuantizar.

Uso:
    python src\\quantize.py --ckpt <last.pt> --out <export\\dami-1.0\\dami-1.0-7m-es-int4.pt> \\
        --name Dami-7M --tokenizer tokenizer-4k.json.gz [--group 128] [--embed-group 64]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import LM, ModelConfig  # noqa: E402


def quantize_tensor(w: torch.Tensor, group: int) -> dict:
    out_f, in_f = w.shape
    assert in_f % group == 0, (w.shape, group)
    g = w.float().reshape(out_f, in_f // group, group)
    scale = (g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = torch.round(g / scale).clamp(-8, 7).to(torch.int16) + 8  # 0..15
    q = q.reshape(out_f, in_f).to(torch.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return {"packed": packed, "scale": scale.squeeze(-1).to(torch.float16).contiguous(),
            "shape": [out_f, in_f], "group": group}


def dequantize_tensor(d: dict) -> torch.Tensor:
    p = d["packed"]
    lo, hi = (p & 0x0F).to(torch.int16) - 8, (p >> 4).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(d["shape"]).float()
    out_f, in_f = d["shape"]
    g = q.reshape(out_f, in_f // d["group"], d["group"]) * d["scale"].float().unsqueeze(-1)
    return g.reshape(out_f, in_f)


def export(model_state: dict, cfg: dict, name: str, version: str, tokenizer: str, group: int,
           embed_group: int) -> dict:
    tensors, groups = {}, {}
    for k, v in model_state.items():
        if v.dim() == 2:
            gs = embed_group if k.startswith("embed") else group
            tensors[k] = quantize_tensor(v, gs)
            groups[k] = gs
        else:
            tensors[k] = v.to(torch.float16).contiguous()
    return {"format": "int4-sym-group", "name": name, "version": version, "arch": cfg,
            "tokenizer_file": tokenizer, "group_sizes": groups, "tensors": tensors}


def load_exported(path: str, device: str = "cpu") -> tuple[LM, dict]:
    """Carga el archivo int4 tal cual se entrega y devuelve el modelo (pesos descuantizados)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = LM(ModelConfig(**blob["arch"]))
    state = {k: (dequantize_tensor(v) if isinstance(v, dict) else v.float()) for k, v in blob["tensors"].items()}
    model.load_state_dict(state)
    return model.to(device).eval(), blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--embed-group", type=int, default=128)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    blob = export(ck["model"], ck["config"]["model"], a.name, a.version, a.tokenizer, a.group, a.embed_group)
    blob["trained_step"] = ck["step"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(out)
    print(f"{out}: {out.stat().st_size:,} bytes (paso {ck['step']})")


if __name__ == "__main__":
    main()
