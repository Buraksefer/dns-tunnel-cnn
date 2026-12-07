"""GPU'nun PyTorch tarafindan gorunup gorunmedigini kontrol eder.

Calistir:  python check_gpu.py
"""

import torch

print("PyTorch surumu :", torch.__version__)
print("CUDA var mi?   :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA surumu    :", torch.version.cuda)
    print("GPU            :", torch.cuda.get_device_name(0))
    # Kucuk bir hesabi GPU'da yapip calistigini dogrula
    x = torch.rand(3, 3, device="cuda")
    y = x @ x
    print("GPU testi basarili. Ornek sonuc toplami:", float(y.sum()))
else:
    print("UYARI: GPU gorunmuyor. Model CPU'da (yavas) calisacak.")
    print("PyTorch'u CUDA'li surumle kurdugundan emin ol (README'ye bak).")
