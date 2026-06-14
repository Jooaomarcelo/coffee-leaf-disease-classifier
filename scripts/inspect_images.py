import os
import glob
from PIL import Image
import numpy as np

base_search_paths = [
    r"c:\Users\JoaoM\Documentos\Faculdade\7º Semestre\Visão Computacional\Bases de Dados\wholeleaves-preprocessed",
]

print("Scanning wholeleaves paths...")
found = False
for path in base_search_paths:
    if os.path.exists(path):
        print(f"Path exists: {path}")
        image_files = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            image_files.extend(glob.glob(os.path.join(path, "**", ext), recursive=True))
        
        if image_files:
            print(f"  Found {len(image_files)} images. Inspecting the first few:")
            for img_path in image_files[:3]:
                try:
                    img = Image.open(img_path)
                    img_np = np.array(img)
                    print(f"    File: {os.path.basename(img_path)}")
                    print(f"      Size: {img.size}, Mode: {img.mode}")
                    corners = [
                        list(img_np[0, 0]),
                        list(img_np[0, -1]),
                        list(img_np[-1, 0]),
                        list(img_np[-1, -1])
                    ]
                    print(f"      Corner pixel values (top-left, top-right, bottom-left, bottom-right): {corners}")
                except Exception as e:
                    print(f"      Error reading {img_path}: {e}")
            found = True
            break
if not found:
    print("No wholeleaves images found.")
