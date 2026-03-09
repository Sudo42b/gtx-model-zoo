import ast

def get_class_code(filepath, class_names):
    with open(filepath, 'r') as f:
        source = f.read()
    tree = ast.parse(source)
    extracted = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in class_names:
            extracted.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.FunctionDef) and node.name in class_names:
            extracted.append(ast.get_source_segment(source, node))
    return '\n\n'.join(extracted)

conv_classes = ['Conv', 'Concat', 'autopad', 'make_divisible', 'DWConv']
block_classes = ['Bottleneck', 'C2f', 'C3', 'C3k', 'C3k2', 'Attention', 'AAttn', 'ABlock', 'A2C2f', 'DFL']
head_classes = ['Detect']
tal_classes = ['make_anchors', 'dist2bbox']

out = "import torch\nimport torch.nn as nn\nimport math\nimport copy\nfrom pkg_resources import parse_version\n\n"
out += "TORCH_1_10 = parse_version(torch.__version__) >= parse_version('1.10.0')\n\n"
out += get_class_code('ultralytics/nn/modules/conv.py', conv_classes) + '\n\n'
out += get_class_code('ultralytics/nn/modules/block.py', block_classes) + '\n\n'
out += get_class_code('ultralytics/nn/modules/head.py', head_classes) + '\n\n'
out += get_class_code('ultralytics/utils/tal.py', tal_classes) + '\n\n'

with open('yolov12_modules.py', 'w') as f:
    f.write(out)
