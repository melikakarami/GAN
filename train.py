import os
import torch
import torch.nn as nn
import torch.optim as optim
from models.generator import Generator
from models.discriminator import Discriminator
from utils.dataloader import get_data_loader
from utils.save_samples import save_generated_images
from config import *

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloader = get_data_loader(BATCH_SIZE)
    
    G = Generator(LATENT_DIM, IMG_CHANNELS).to(device)
    D = Discriminator().to(device)
    
    criterion = nn.BCELoss()
    opt_G = optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))

    os.makedirs("models", exist_ok=True)

    for epoch in range(EPOCHS):
        for i, (imgs, _) in enumerate(dataloader):
            real = imgs.to(device)
            batch_size = real.size(0)
            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)

            # --------------------
            # Train Generator
            # --------------------
            z = torch.randn(batch_size, LATENT_DIM).to(device)
            gen_imgs = G(z)
            g_loss = criterion(D(gen_imgs), valid)
            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            # --------------------
            # Train Discriminator
            # --------------------
            real_loss = criterion(D(real), valid)
            fake_loss = criterion(D(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

        print(f"Epoch [{epoch+1}/{EPOCHS}]  D_loss: {d_loss.item():.4f}  G_loss: {g_loss.item():.4f}")
        save_generated_images(gen_imgs[:25], epoch)

    # فقط مدل نهایی ذخیره شود
    torch.save(G.state_dict(), "models/generator_final.pt")
    torch.save(D.state_dict(), "models/discriminator_final.pt")
    print("✅ Final models saved.")

if __name__ == "__main__":
    train()
