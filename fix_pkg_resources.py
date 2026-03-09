with open('yolov12_modules.py', 'r') as f:
    content = f.read()
content = content.replace("from pkg_resources import parse_version", "import re\n\ndef parse_version(v):\n    return [int(x) for x in re.sub(r'[^0-9.]', '', v).split('.') if x]")
with open('yolov12_modules.py', 'w') as f:
    f.write(content)
