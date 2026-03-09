import glob
import os
import re

for filepath in glob.glob('yolov12_standalone/modules/*.py'):
    with open(filepath, 'r') as f:
        content = f.read()

    # Remove all from ultralytics.* imports and replace with a local or standard PyTorch equivalent if necessary.
    content = re.sub(r'from ultralytics\.utils\..* import .*', '', content)
    content = re.sub(r'from ultralytics\.utils import .*', '', content)
    content = re.sub(r'from ultralytics\..* import .*', '', content)
    
    # Add our local math utils
    if 'head.py' in filepath:
        content = 'from .utils_math import make_anchors, dist2bbox\n' + content

    with open(filepath, 'w') as f:
        f.write(content)
