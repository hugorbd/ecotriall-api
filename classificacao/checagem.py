import torch

print("torch:", torch.__version__)
print("cuda disponivel:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("vram total (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))