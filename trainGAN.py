import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

from model import Discriminator, Generator, weights_init


def main():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Device: {device}")

    # ===== ГИПЕРПАРАМЕТРЫ =====
    epochs = 100
    batch_size = 16
    g_lr = 0.0002
    d_lr = 0.0001
    latent_dim = 100
    num_classes = 102  # Oxford Flowers 102: 102 класса цветов
    img_size = 64
    img_channels = 3
    class_loss_weight = 0.1
    real_label_value = 0.9
    fake_label_value = 0.0

    # ===== МОДЕЛИ =====
    G = Generator(
        latent_dim=latent_dim,
        num_classes=num_classes,
        img_channels=img_channels,
    ).to(device)
    D = Discriminator(
        img_channels=img_channels,
        num_classes=num_classes,
    ).to(device)

    G.apply(weights_init)
    D.apply(weights_init)

    print(f"Generator params: {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator params: {sum(p.numel() for p in D.parameters()):,}")

    # ===== ОПТИМИЗАТОРЫ =====
    G_optimizer = optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    D_optimizer = optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))

    # ===== ФУНКЦИИ ПОТЕРЬ =====
    adversarial_loss = nn.BCEWithLogitsLoss()
    auxiliary_loss = nn.CrossEntropyLoss()

    # ===== DATALOADER =====
    transform = transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    print("Загрузка Oxford Flowers 102... (~330 MB при первом запуске)")
    train_dataset = ConcatDataset(
        [
            datasets.Flowers102(
                root="flowers102",
                split=split,
                download=True,
                transform=transform,
            )
            for split in ("train", "val", "test")
        ]
    )

    print(f"Всего обучающих изображений цветов: {len(train_dataset)}")
    print(f"Количество классов цветов: {num_classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4 if use_cuda else 0,
        pin_memory=use_cuda,
        persistent_workers=use_cuda,
        prefetch_factor=4 if use_cuda else None,
    )

    # ===== ОБУЧЕНИЕ =====
    print("\nНачинаем обучение AC-GAN для генерации цветов...\n")

    scaler_G = torch.amp.GradScaler("cuda", enabled=use_cuda)
    scaler_D = torch.amp.GradScaler("cuda", enabled=use_cuda)

    for epoch in range(epochs):
        epoch_start = time.time()
        epoch_d_loss = 0.0
        epoch_g_loss = 0.0
        num_batches = 0

        for idx, (imgs, labels) in enumerate(train_loader):
            current_batch_size = imgs.shape[0]
            imgs = imgs.to(device)
            labels = labels.to(device).long()

            real_labels = torch.full(
                (current_batch_size, 1),
                real_label_value,
                device=device,
            )
            fake_labels = torch.full(
                (current_batch_size, 1),
                fake_label_value,
                device=device,
            )

            # ===== ОБУЧЕНИЕ ДИСКРИМИНАТОРА =====
            D_optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_cuda):
                real_fake_pred_real, class_pred_real = D(imgs)

                noise = torch.randn(current_batch_size, latent_dim, device=device)
                fake_class_labels = torch.randint(
                    0,
                    num_classes,
                    (current_batch_size,),
                    device=device,
                )
                fake_labels_one_hot = torch.zeros(
                    current_batch_size,
                    num_classes,
                    device=device,
                )
                fake_labels_one_hot.scatter_(1, fake_class_labels.unsqueeze(1), 1)

                fake_imgs = G(noise, fake_labels_one_hot)
                real_fake_pred_fake, _ = D(fake_imgs.detach())

                d_real_loss = adversarial_loss(real_fake_pred_real, real_labels)
                d_fake_loss = adversarial_loss(real_fake_pred_fake, fake_labels)
                d_adversarial_loss = d_real_loss + d_fake_loss

                d_class_loss = auxiliary_loss(class_pred_real, labels)

                D_loss = d_adversarial_loss + class_loss_weight * d_class_loss

            scaler_D.scale(D_loss).backward()
            scaler_D.step(D_optimizer)
            scaler_D.update()

            # ===== ОБУЧЕНИЕ ГЕНЕРАТОРА =====
            G_optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_cuda):
                target_real = torch.ones(current_batch_size, 1, device=device)
                target_flower_labels = torch.randint(
                    0,
                    num_classes,
                    (current_batch_size,),
                    device=device,
                )
                target_flower_one_hot = torch.zeros(
                    current_batch_size,
                    num_classes,
                    device=device,
                )
                target_flower_one_hot.scatter_(1, target_flower_labels.unsqueeze(1), 1)

                fake_imgs = G(noise, target_flower_one_hot)
                real_fake_pred_fake, class_pred_fake = D(fake_imgs)

                g_adversarial_loss = adversarial_loss(real_fake_pred_fake, target_real)
                g_class_loss = auxiliary_loss(class_pred_fake, target_flower_labels)

                G_loss = g_adversarial_loss + class_loss_weight * g_class_loss

            scaler_G.scale(G_loss).backward()
            scaler_G.step(G_optimizer)
            scaler_G.update()

            epoch_d_loss += D_loss.item()
            epoch_g_loss += G_loss.item()
            num_batches += 1

            if (idx + 1) % 50 == 0:
                print(
                    f"Epoch {epoch:3d} | Batch {idx + 1:4d}/{len(train_loader)} | "
                    f"D_loss: {D_loss.item():.3f} | G_loss: {G_loss.item():.3f} | "
                    f"D_adv: {d_adversarial_loss.item():.3f} | "
                    f"G_adv: {g_adversarial_loss.item():.3f}"
                )

        epoch_time = time.time() - epoch_start
        avg_d_loss = epoch_d_loss / num_batches
        avg_g_loss = epoch_g_loss / num_batches

        print(
            f"Epoch {epoch:3d} completed in {epoch_time:.1f}s | "
            f"Avg D_loss: {avg_d_loss:.3f} | Avg G_loss: {avg_g_loss:.3f}"
        )

        if (epoch + 1) % 10 == 0:
            torch.save(G.state_dict(), f"Generator_flowers_epoch_{epoch}.pth")
            torch.save(D.state_dict(), f"Discriminator_flowers_epoch_{epoch}.pth")
            print("  ✓ Model saved")

        print()

    print("Обучение завершено!")


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
