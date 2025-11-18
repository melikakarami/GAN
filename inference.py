import torch
import os
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from models.generator import Generator
from config import LATENT_DIM, IMG_CHANNELS

def generate_images(model_path="models/generator_final.pt",
                    output_path="outputs/inference_result.png",
                    num_samples=25, nrow=5, device=None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # مدل را تعریف و بارگذاری کن
    generator = Generator(LATENT_DIM, IMG_CHANNELS).to(device)
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()

    # تولید نویز و تصویر
    z = torch.randn(num_samples, LATENT_DIM).to(device)
    with torch.no_grad():
        fake_imgs = generator(z)

    # ذخیره و نمایش خروجی
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    vutils.save_image(fake_imgs, output_path, nrow=nrow, normalize=True)

    print(f"✅ {num_samples} images saved to: {output_path}")

    # نمایش با matplotlib
    grid = vutils.make_grid(fake_imgs, nrow=nrow, normalize=True)
    plt.figure(figsize=(6, 6))
    plt.axis("off")
    plt.title("Generated Samples")
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.show()

if __name__ == "__main__":
    generate_images()
