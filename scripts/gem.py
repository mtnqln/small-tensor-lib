from typing import Literal

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def gemv_from_safetensor(path:str, layer_name:str, precision:Literal["bf16","fp32"]="bf16"):

    with safe_open(path, "pt") as f:
        W=f.get_tensor(layer_name)

    if precision=="bf16":
        W = W.bfloat16()
        x = torch.rand(size=(W.shape[-1],)).bfloat16()
    else:
        W = W.float()
        x = torch.rand(size=(W.shape[-1],)).float()

    y = W@x

    tensors = {
        "y": y,
        "x": x
    }
    save_file(tensors, "tests/data/gemv.safetensors")

if __name__=="__main__":
    gemv_from_safetensor(path="model/model.safetensors-00001-of-00001.safetensors",layer_name="mtp.layers.0.mlp.up_proj.weight")
