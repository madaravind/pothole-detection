import os
import shutil
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split

dataset_path = "../pothole_raw"

images_path = os.path.join(dataset_path, "images")
annotations_path = os.path.join(dataset_path, "annotations")

base_output = "dataset"
train_img = os.path.join(base_output, "images/train")
val_img = os.path.join(base_output, "images/val")
train_lbl = os.path.join(base_output, "labels/train")
val_lbl = os.path.join(base_output, "labels/val")

for p in [train_img, val_img, train_lbl, val_lbl]:
    os.makedirs(p, exist_ok=True)

def convert(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh

xml_files = [f for f in os.listdir(annotations_path) if f.endswith(".xml")]

train_files, val_files = train_test_split(xml_files, test_size=0.2, random_state=42)

def find_image(base_name):
    for ext in [".jpg", ".png", ".jpeg"]:
        path = os.path.join(images_path, base_name + ext)
        if os.path.exists(path):
            return path, base_name + ext
    return None, None

def process(files, img_out, lbl_out):
    for file in files:
        xml_path = os.path.join(annotations_path, file)

        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)

        objects = root.findall("object")

        if len(objects) == 0:
            continue

        base_name = file.replace(".xml", "")
        img_path, img_name = find_image(base_name)

        if img_path is None:
            print(f"Missing image: {base_name}")
            continue

        txt_path = os.path.join(lbl_out, base_name + ".txt")

        with open(txt_path, "w") as f:
            for obj in objects:
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue

                xmin = float(bbox.find("xmin").text)
                xmax = float(bbox.find("xmax").text)
                ymin = float(bbox.find("ymin").text)
                ymax = float(bbox.find("ymax").text)

                cls_id = 0  # single class

                bb = convert((w, h), (xmin, xmax, ymin, ymax))
                f.write(f"{cls_id} {' '.join(map(str, bb))}\n")

        shutil.copy(img_path, os.path.join(img_out, img_name))

process(train_files, train_img, train_lbl)
process(val_files, val_img, val_lbl)

print("✅ DONE — dataset ready")