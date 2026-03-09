import torch
from yolov12_modules import A2C2f

print("Testing A2C2f(384, 128, n=1, shortcut=False, g=1, e=-1)")
try:
    m = A2C2f(384, 128, n=1, shortcut=False, g=1, e=-1)
    print("Success!")
except Exception as e:
    print(f"Error: {e}")
