"""
FAZA 2 — U-Net arhitektura za semantičku segmentaciju brodova.

U-Net ima dva dijela:
  - encoder (silazna putanja): postepeno smanjuje sliku i hvata "šta je na slici"
  - decoder (uzlazna putanja): vraća na originalnu rezoluciju i hvata "gdje je"
  - skip veze: spajaju encoder i decoder na istom nivou da se ne izgubi detalj

Ulaz:  RGB slika (3 kanala)
Izlaz: 1 kanal (logit po pikselu; sigmoid -> vjerovatnoća da je piksel brod)
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Dva puta (conv 3x3 -> BatchNorm -> ReLU). Osnovni gradivni blok U-Neta."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 64):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        # Dno (bottleneck)
        self.bottleneck = DoubleConv(base * 8, base * 16)

        # Decoder (ConvTranspose udvostručuje rezoluciju)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        # Izlaz: 1x1 conv svede na out_ch kanala
        self.out = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        # Encoder + pamćenje izlaza za skip veze
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        # Decoder: uzlazni sample + spajanje (concat) sa odgovarajućim encoder izlazom
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out(d1)  # logiti (bez sigmoida — sigmoid ide u lossu/inferenci)


if __name__ == "__main__":
    # Brzi test: provjeri da izlaz ima isti prostorni oblik kao ulaz
    net = UNet()
    dummy = torch.randn(2, 3, 256, 256)
    y = net(dummy)
    print("Ulaz :", tuple(dummy.shape))
    print("Izlaz:", tuple(y.shape))
    assert y.shape == (2, 1, 256, 256), "Izlaz nema očekivani oblik!"
    print("U-Net forward OK")
