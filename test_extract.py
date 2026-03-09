import ast

def extract_func(filepath, func_names):
    with open(filepath, 'r') as f:
        tree = ast.parse(f.read())
    
    extracted = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in func_names:
            extracted.append(ast.unparse(node))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in func_names:
                    extracted.append(ast.unparse(node))
    return '\n\n'.join(extracted)

print(extract_func('ultralytics/utils/tal.py', ['make_anchors', 'dist2bbox', 'dist2rbox']))
print(extract_func('ultralytics/utils/ops.py', ['xywhr2xyxyxyxy']))
