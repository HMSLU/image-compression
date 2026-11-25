# image-compression/src/import/import_image.py

from PIL import Image


def import_image(image_path_str):
    img = Image.open(image_path_str).convert("L")

    print(img.size)  # should print (2048, 2048)
    print(img.mode)  # should print L

    return img