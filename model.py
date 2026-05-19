import torch
import torch.nn as nn

"""
AC-GAN architectures for flower image generation.
The generator creates RGB images, and the discriminator predicts
both real/fake probability and the flower class.
"""


def weights_init(m):
    """Initialize weights for stable GAN training."""
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """Generator for 64x64 RGB images."""

    def __init__(self, latent_dim=100, num_classes=102, img_channels=3, feature_map_size=64):
        super(Generator, self).__init__()

        self.latent_dim = latent_dim
        self.num_classes = num_classes

        self.projection = nn.Linear(
            latent_dim + num_classes,
            feature_map_size * 8 * 4 * 4,
        )

        self.main = nn.Sequential(
            nn.ConvTranspose2d(
                feature_map_size * 8,
                feature_map_size * 4,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(
                feature_map_size * 4,
                feature_map_size * 2,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(
                feature_map_size * 2,
                feature_map_size,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(feature_map_size),
            nn.ReLU(True),
            nn.ConvTranspose2d(
                feature_map_size,
                img_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        """
        Args:
            noise: (batch, latent_dim) random noise
            labels: (batch, num_classes) one-hot encoded flower classes
        """
        gen_input = torch.cat([noise, labels], dim=1)
        x = self.projection(gen_input)
        x = x.view(x.size(0), -1, 4, 4)
        return self.main(x)


class Discriminator(nn.Module):
    """Discriminator predicts image realism and flower class."""

    def __init__(self, img_channels=3, feature_map_size=64, num_classes=102):
        super(Discriminator, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(img_channels, feature_map_size, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_map_size, feature_map_size * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_map_size * 2, feature_map_size * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(feature_map_size * 4, feature_map_size * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_map_size * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.real_fake_head = nn.Sequential(
            nn.Conv2d(feature_map_size * 8, 1, 4, 1, 0, bias=False),
            nn.Flatten(),
        )

        self.classifier_head = nn.Sequential(
            nn.Conv2d(feature_map_size * 8, num_classes, 4, 1, 0, bias=False),
            nn.Flatten(),
        )

    def forward(self, x):
        """
        Returns:
            real_fake_logits: (batch, 1)
            class_logits: (batch, num_classes)
        """
        features = self.features(x)
        real_fake_logits = self.real_fake_head(features)
        class_logits = self.classifier_head(features)
        return real_fake_logits, class_logits
