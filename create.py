from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from model import Generator


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Параметры должны совпадать с trainGAN.py
latent_dim = 100
num_classes = 102
img_channels = 3
feature_map_size = 64
checkpoint_path = Path("Generator_flowers_epoch_9.pth")
available_checkpoints = sorted(
    Path(".").glob("Generator_flowers_epoch_*.pth"),
    key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
)
if available_checkpoints:
    checkpoint_path = available_checkpoints[-1]

G = Generator(
    latent_dim=latent_dim,
    num_classes=num_classes,
    img_channels=img_channels,
    feature_map_size=feature_map_size,
).to(device)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Не найден файл {checkpoint_path}. Сначала обучите модель в trainGAN.py "
        "или укажите путь к существующему чекпоинту."
    )

state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
G.load_state_dict(state_dict)
G.eval()
print("✓ Model loaded successfully")


def make_flower_labels(num_images, class_id=None, device="cuda"):
    if class_id is not None and not 0 <= class_id < num_classes:
        raise ValueError(f"class_id должен быть в диапазоне 0..{num_classes - 1}")

    if class_id is None:
        label_ids = torch.randint(0, num_classes, (num_images,), device=device)
    else:
        label_ids = torch.full((num_images,), class_id, device=device, dtype=torch.long)

    labels = torch.zeros(num_images, num_classes, device=device)
    labels.scatter_(1, label_ids.unsqueeze(1), 1)
    return labels, label_ids


def generate_images(generator, num_images=16, latent_dim=100, class_id=None, device="cuda"):
    """
    Генерирует изображения цветов с помощью AC-GAN генератора.

    Args:
        generator: модель генератора
        num_images: количество изображений
        latent_dim: размерность латентного пространства
        class_id: индекс класса цветов из Oxford Flowers 102, от 0 до 101.
                  Если None, классы выбираются случайно.
        device: устройство
    """
    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, device=device)
        labels, label_ids = make_flower_labels(num_images, class_id, device)

        generated_images = generator(noise, labels)
        generated_images = (generated_images + 1) / 2
        generated_images = torch.clamp(generated_images, 0, 1)

    return generated_images, label_ids


num_images = 16
class_id = None

class_text = "random classes" if class_id is None else f"class_id={class_id}"
print(f"Generating {num_images} flower images ({class_text})...")
generated_imgs, generated_label_ids = generate_images(
    G,
    num_images=num_images,
    latent_dim=latent_dim,
    class_id=class_id,
    device=device,
)

plt.figure(figsize=(10, 10))
grid = make_grid(generated_imgs, nrow=4, padding=2, normalize=False)
plt.imshow(grid.permute(1, 2, 0).cpu())
plt.axis("off")
plt.title(f"Generated Flowers - AC-GAN ({class_text})", fontsize=16)
plt.tight_layout()
plt.savefig("generated_flowers.png", dpi=150, bbox_inches="tight")
plt.show()

print("Images saved to 'generated_flowers.png'")
print(f"Generated images shape: {generated_imgs.shape}")
print(f"Generated class ids: {generated_label_ids.cpu().tolist()}")


def generate_multiple_variations(
    generator,
    num_variations=4,
    num_per_variation=4,
    latent_dim=100,
    class_id=None,
    device="cuda",
):
    """Генерирует несколько вариаций цветов при разном шуме."""
    with torch.no_grad():
        fig, axes = plt.subplots(
            num_variations,
            num_per_variation,
            figsize=(num_per_variation * 2, num_variations * 2),
        )

        for i in range(num_variations):
            noise = torch.randn(num_per_variation, latent_dim, device=device)
            labels, label_ids = make_flower_labels(num_per_variation, class_id, device)

            images = generator(noise, labels)
            images = (images + 1) / 2
            images = torch.clamp(images, 0, 1)

            for j in range(num_per_variation):
                axes[i, j].imshow(images[j].permute(1, 2, 0).cpu())
                axes[i, j].axis("off")
                if j == 0:
                    axes[i, j].set_ylabel(f"Class {label_ids[j].item()}", fontsize=10)

        title_class = "Random Classes" if class_id is None else f"Class: {class_id}"
        plt.suptitle(f"Multiple Flower Variations ({title_class})", fontsize=14)
        plt.tight_layout()
        plt.savefig("flower_variations.png", dpi=150)
        plt.show()


generate_multiple_variations(
    G,
    num_variations=3,
    num_per_variation=4,
    latent_dim=latent_dim,
    class_id=class_id,
    device=device,
)
