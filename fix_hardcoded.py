with open("yolov12_hardcoded.py", "r") as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if "self.layer6 = A2C2f" in line:
        new_lines.append("        self.layer6 = A2C2f(128, 128, n=2, shortcut=True, g=1, e=4.0)\n")
    elif "self.layer8 = A2C2f" in line:
        new_lines.append("        self.layer8 = A2C2f(256, 256, n=2, shortcut=True, g=1, e=1.0)\n")
    elif "self.layer11 = A2C2f" in line:
        new_lines.append("        self.layer11 = A2C2f(256 + 128, 128, n=1, shortcut=False, g=1, e=-0.5)\n")
    elif "self.layer14 = A2C2f" in line:
        new_lines.append("        self.layer14 = A2C2f(128 + 128, 64, n=1, shortcut=False, g=1, e=-0.5)\n")
    elif "self.layer17 = A2C2f" in line:
        new_lines.append("        self.layer17 = A2C2f(64 + 128, 128, n=1, shortcut=False, g=1, e=-0.5)\n")
    else:
        new_lines.append(line)

with open("yolov12_hardcoded.py", "w") as f:
    f.writelines(new_lines)
