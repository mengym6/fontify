"""v7.7 conditional PatchGAN for the JT/FULL lower glyph (hinge loss, spectral norm).

The discriminator is deliberately *not* registered as a submodule of the generator, so the
generator optimizer, layer-decay groups, DDP wrapper and strict checkpoint keys stay unchanged.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

from util.pen_loss import linear_gray01


class PatchDiscriminator(nn.Module):
    """70x70-style pure SN-PatchGAN on [printed gray, calligraphy gray] (2 x 448 x 448).

    Omits GroupNorm/InstanceNorm after spectral_norm so the 1-Lipschitz bound holds and
    sample-level normalization cannot make hinge logits oscillate around zero.
    """

    def __init__(self, in_channels=2, width=64):
        super().__init__()

        def block(cin, cout, stride):
            return [
                spectral_norm(nn.Conv2d(cin, cout, 4, stride, 1)),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        self.net = nn.Sequential(
            *block(in_channels, width, 2),
            *block(width, width * 2, 2),
            *block(width * 2, width * 4, 2),
            *block(width * 4, width * 8, 1),
            spectral_norm(nn.Conv2d(width * 8, 1, 4, 1, 1)),
        )

    def forward(self, condition_gray, glyph_gray):
        x = torch.cat((condition_gray, glyph_gray), 1) * 2.0 - 1.0
        return self.net(x)


def attach_discriminator(model, disc):
    object.__setattr__(model, "_v7_disc", disc)


def get_discriminator(model):
    return getattr(model, "_v7_disc", None)


def glyph_pair(image_lower, glyph_lower):
    """Gray [0,1] condition (printed glyph) and glyph maps; glyph keeps gradients, no clamp."""
    cond = linear_gray01(image_lower.detach(), clamp=True)
    return cond, linear_gray01(glyph_lower, clamp=False)


def generator_adv_per_sample(disc, image_lower, glyph_lower):
    """Generator hinge score; keeps spectral-norm buffers fixed and leaves D grads untouched."""
    was_training = disc.training
    req = [p.requires_grad for p in disc.parameters()]
    disc.eval()
    for p in disc.parameters():
        p.requires_grad_(False)
    try:
        with torch.autocast(device_type=glyph_lower.device.type, enabled=False):
            cond, g = glyph_pair(image_lower.float(), glyph_lower.float())
            return -disc(cond, g).mean(dim=(1, 2, 3))
    finally:
        for p, r in zip(disc.parameters(), req):
            p.requires_grad_(r)
        disc.train(was_training)


def discriminator_hinge(disc, image_lower, real_lower, fake_lower):
    with torch.autocast(device_type=real_lower.device.type, enabled=False):
        cond, real = glyph_pair(image_lower.float(), real_lower.float())
        _, fake = glyph_pair(image_lower.float(), fake_lower.float().detach())
        d_real, d_fake = disc(cond, real), disc(cond, fake)
        loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
        return loss, d_real.mean().detach(), d_fake.mean().detach()
