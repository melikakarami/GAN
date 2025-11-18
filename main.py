import os
import sys
import argparse
import matplotlib.pyplot as plt
from PIL import Image

# اضافه کردن مسیر پروژه برای import ماژول‌ها
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from train import train
from config import EPOCHS

# تابع برای نمایش خروجی‌ها
def show_result(epoch, output_dir="outputs"):
    img_path = os.path.join(output_dir, f"epoch_{epoch}.png")
    if os.path.exists(img_path):
        img = Image.open(img_path)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Generated Samples - Epoch {epoch}")
        plt.show()
    else:
        print(f"⚠️ Image not found: {img_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help="Train the model")
    parser.add_argument('--show', type=int, help="Show result of a specific epoch")
    args = parser.parse_args()

    if args.train:
        train()

    if args.show is not None:
        show_result(args.show)

if __name__ == "__main__":
    main()
