import torch
import torch.nn as nn
import torch.nn.functional as F

# Spectral 1D Branch (1D-CNN)
class Spectral1D_Branch(nn.Module):
    def __init__(self, spectral_dim, out_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv_reduce = nn.Conv1d(96, out_dim, kernel_size=1)

    def forward(self, x):  # x: [B, 1, P]
        f1 = self.relu(self.conv1(x))      # [B, 64, P]
        f2 = self.relu(self.conv2(f1))     # [B, 32, P]
        f_concat = torch.cat([f1, f2], dim=1)  # [B, 96, P]
        f_out = self.conv_reduce(f_concat)     # [B, out_dim, P]
        f_out = f_out.mean(dim=2, keepdim=True)  # [B, out_dim, 1]
        return f_out.view(x.size(0), -1, 1, 1)    # [B, out_dim, 1, 1]


# Spatial 2D Branch (Deformable CNN)
class Spatial2D_Branch(nn.Module):
    def __init__(self, in_channels, patch_size, out_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv_reduce = nn.Conv2d(96, out_dim, kernel_size=1)

    def forward(self, x):  # x: [B, C, H, W]
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f_concat = torch.cat([f1, f2], dim=1)  # [B, 96, H, W]
        return self.conv_reduce(f_concat)      # [B, out_dim, H, W]


# Spectral-Spatial 3D Branch
class SpectralSpatial3D_Branch(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.conv3d_1 = nn.Conv3d(1, 64, kernel_size=3, padding=1)
        self.conv3d_2 = nn.Conv3d(64, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.proj_conv = nn.Conv3d(96, out_dim, kernel_size=1)

    def forward(self, x):  # x: [B, 1, P, H, W]
        f1 = self.relu(self.conv3d_1(x))   # [B, 64, P, H, W]
        f2 = self.relu(self.conv3d_2(f1))  # [B, 32, P, H, W]
        f_concat = torch.cat([f1, f2], dim=1)  # [B, 96, P, H, W]
        f_out = self.proj_conv(f_concat)       # [B, out_dim, P, H, W]
        f_out = f_out.mean(dim=2)              # spectral mean → [B, out_dim, H, W]
        return f_out


# Fusion + PDDRA
class FusionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x1, x2, x3):
        x_cat = torch.cat([x1, x2, x3], dim=1)
        return self.conv1x1(x_cat)


# PDDRA Attention
class DCAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_MLP = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        avg_out = self.shared_MLP(self.avg_pool(x).view(b, c))
        max_out = self.shared_MLP(self.max_pool(x).view(b, c))
        scale = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * scale


class DSAM(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(x_cat))
        return x * attn


class CDIM(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, num_kernels=4, bottleneck=64):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels * 2, out_channels, kernel_size, padding=kernel_size // 2)
            for _ in range(num_kernels)
        ])
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels * 2, bottleneck),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, num_kernels)
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x_c, x_s):
        x_cat = torch.cat([x_c, x_s], dim=1)
        b, c, h, w = x_cat.size()
        weights = self.softmax(self.fc(self.gap(x_cat).view(b, -1)))
        out = 0
        for i, conv in enumerate(self.convs):
            weight = weights[:, i].view(b, 1, 1, 1)
            out += conv(x_cat) * weight
        return out


class PDDRA_Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dcam = DCAM(channels)
        self.dsam = DSAM()
        self.cdim = CDIM(in_channels=channels, out_channels=channels)

    def forward(self, x):
        x_c = self.dcam(x)
        x_s = self.dsam(x)
        return self.cdim(x_c, x_s) + x


# Main Network
class MDSF_DCNNet_WithAttention_Classifier(nn.Module):
    def __init__(self, spectral_dim=128, patch_size=5, output_dim=128):
        super().__init__()
        self.branch_1d = Spectral1D_Branch(spectral_dim, output_dim)
        self.branch_2d = Spatial2D_Branch(spectral_dim, patch_size, output_dim)
        self.branch_3d = SpectralSpatial3D_Branch(output_dim)

        self.fusion = FusionModule(in_channels=output_dim * 3, out_channels=output_dim)
        self.attention = PDDRA_Block(channels=output_dim)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(output_dim, output_dim // 2),
            nn.BatchNorm1d(output_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(output_dim // 2, 1),
        )

    def forward(self, x_1d, x_2d, x_3d):
        f1 = self.branch_1d(x_1d)     # [B, C, 1, 1]
        f2 = self.branch_2d(x_2d)     # [B, C, H, W]
        f3 = self.branch_3d(x_3d)     # [B, C, H, W]
        fused = self.fusion(f1, f2, f3)  # [B, C, H, W]
        attn_out = self.attention(fused)  # [B, C, H, W]
        return self.classifier(attn_out)  # [B, 1]
