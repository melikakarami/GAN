import torchvision.utils as vutils
import os
import torch

def save_generated_images(fake_imgs, epoch, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    vutils.save_image(fake_imgs, f"{output_dir}/epoch_{epoch}.png", normalize=True)
