"""MAE / PSNR (8-bit RGB) of each render against a reference: metric.py <ref.png> <img.png>..."""

import json
import sys

import numpy as np
from PIL import Image

ref = np.asarray(Image.open(sys.argv[1]).convert("RGB"), float)
for f in sys.argv[2:]:
    x = np.asarray(Image.open(f).convert("RGB"), float)
    d = np.abs(x - ref)
    mse = (d**2).mean()
    print(
        json.dumps(
            {
                "file": f.split("/")[-1],
                "mae": round(d.mean(), 3),
                "psnr": round(10 * np.log10(255**2 / max(mse, 1e-12)), 2),
                "mean": round(x.mean(), 2),
                "ref_mean": round(ref.mean(), 2),
            }
        )
    )
