import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class ExposureSynthesizer(nn.Module):
    def __init__(self, in_channels=3, out_channels=6):
        """
        out_channels=6 because we output two 3-channel images:
        channels 0:3 -> underexposed (-2.7 EV)
        channels 3:6 -> overexposed (+2.7 EV)
        """
        super().__init__()
        
        # Encoder
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(1024, 512)
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder
        return self._forward_impl(x1, x2, x3, x4, x5)

    def _forward_impl(self, x1, x2, x3, x4, x5):
        d1 = self.up1(x5)
        # Pad d1 if necessary
        diffY = x4.size()[2] - d1.size()[2]
        diffX = x4.size()[3] - d1.size()[3]
        d1 = F.pad(d1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        d1 = torch.cat([x4, d1], dim=1)
        d1 = self.conv1(d1)
        
        d2 = self.up2(d1)
        diffY = x3.size()[2] - d2.size()[2]
        diffX = x3.size()[3] - d2.size()[3]
        d2 = F.pad(d2, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        d2 = torch.cat([x3, d2], dim=1)
        d2 = self.conv2(d2)
        
        d3 = self.up3(d2)
        diffY = x2.size()[2] - d3.size()[2]
        diffX = x2.size()[3] - d3.size()[3]
        d3 = F.pad(d3, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        d3 = torch.cat([x2, d3], dim=1)
        d3 = self.conv3(d3)
        
        d4 = self.up4(d3)
        diffY = x1.size()[2] - d4.size()[2]
        diffX = x1.size()[3] - d4.size()[3]
        d4 = F.pad(d4, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        d4 = torch.cat([x1, d4], dim=1)
        d4 = self.conv4(d4)
        
        logits = self.outc(d4)
        # return images in [0, 1] range
        return torch.sigmoid(logits)
