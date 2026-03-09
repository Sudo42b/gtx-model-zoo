import os
import sys
import subprocess

try:
    import torch
    print("Torch imported successfully!")
except ImportError as e:
    print(f"Import error: {e}")
