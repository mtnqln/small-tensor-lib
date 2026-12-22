from safetensors import safe_open

with safe_open("model/model.safetensors-00001-of-00001.safetensors", "pt") as f:
    for k in sorted(f.keys()):
        t = f.get_slice(k)
        print(k, t.get_dtype(), t.get_shape())
