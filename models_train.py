from functools import partial
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms as transforms
from timm.models.layers import DropPath, trunc_normal_
from timm.models.vision_transformer import Mlp

from util.vgg_perceptual_loss import VGGPerceptualLoss

from util.vitdet_utils import (
    PatchEmbed,
    add_decomposed_rel_pos,
    get_abs_pos,
    window_partition,
    window_unpartition,
    LayerNorm2D,
)



class Discriminator(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

    def forward(self, x):
        return self.model(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = LayerNorm2D(out_channels)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = LayerNorm2D(out_channels)
        self.act2 = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act2(x)
        x = x + residual
        return x


class ProgressiveDecoder(nn.Module):
    """Progressive 2x PixelShuffle upsampling decoder with cross-patch Conv3x3 + ResidualBlock."""

    def __init__(self, in_dim, patch_size=16, start_dim=512, min_dim=32):
        super().__init__()
        if patch_size < 2 or (patch_size & (patch_size - 1)) != 0:
            raise ValueError(f"ProgressiveDecoder requires power-of-two patch_size, got {patch_size}")
        stages = int(round(math.log2(patch_size)))
        c = min(start_dim, max(min_dim, in_dim // 4))
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, c, kernel_size=1),
            LayerNorm2D(c),
            nn.GELU(),
        )
        blocks = []
        for _ in range(stages):
            c_next = max(min_dim, c // 2)
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(c, c_next * 4, kernel_size=3, padding=1),
                    nn.PixelShuffle(2),
                    LayerNorm2D(c_next),
                    nn.GELU(),
                    ResidualBlock(c_next, c_next),
                )
            )
            c = c_next
        self.up = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            LayerNorm2D(c),
            nn.GELU(),
            nn.Conv2d(c, 3, kernel_size=1, bias=True),
        )

    def forward(self, x, fp32_head=False):
        x = x.permute(0, 3, 1, 2).contiguous()
        _, _, h, w = x.shape
        split_rows = h == 2 * w
        if split_rows:
            # Upsample upper (reference) and lower (target) glyphs independently so 3x3 convs
            # never cross the y=448 seam between stacked characters.
            x = torch.cat((x[:, :, :w], x[:, :, w:]), dim=0)
        x = self.proj(x)
        for stage in self.up:
            x = stage(x)
        if fp32_head:
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = self.head(x.float())
        else:
            x = self.head(x)
        if split_rows:
            top, bot = x.chunk(2, dim=0)
            x = torch.cat((top, bot), dim=2)
        return x


class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        self.vgg16 = models.vgg16(pretrained=False)
        self.vgg16.load_state_dict(torch.load('path/vgg16.pth'))
        self.vgg16.features[:16].eval()
        for param in self.vgg16.parameters():
            param.requires_grad = False

    def forward(self, input, target):
        input_features = self.vgg16(input)
        target_features = self.vgg16(target)
        loss = torch.mean(torch.abs(input_features - target_features))
        return loss


class Attention(nn.Module):
    """Multi-head Attention block with relative position embeddings."""

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        input_size=None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads.
            qkv_bias (bool:  If True, add a learnable bias to query, key, value.
            rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            # initialize relative positional embeddings
            self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

            if not rel_pos_zero_init:
                trunc_normal_(self.rel_pos_h, std=0.02)
                trunc_normal_(self.rel_pos_w, std=0.02)

    def forward(self, x):
        B, H, W, _ = x.shape
        # qkv with shape (3,B,nHead,H*W,C/nHead)
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        # q, k, v with shape (B * nHead, H * W, C/nHead)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))


        attn = attn.softmax(dim=-1)
        x = (attn @ v).view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)

        return x


class Block(nn.Module):
    """Transformer blocks with support of window attention and residual propagation blocks"""

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        use_rel_pos=False,
        rel_pos_zero_init=True,
        window_size=0,
        use_residual_block=False,
        input_size=None,
    ):
        """
        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of attention heads in each ViT block.
            mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
            qkv_bias (bool): If True, add a learnable bias to query, key, value.
            drop_path (float): Stochastic depth rate.
            norm_layer (nn.Module): Normalization layer.
            act_layer (nn.Module): Activation layer.
            use_rel_pos (bool): If True, add relative positional embeddings to the attention map.
            rel_pos_zero_init (bool): If True, zero initialize relative positional parameters.
            window_size (int): Window size for window attention blocks. If it equals 0, then not
                use window attention.
            use_residual_block (bool): If True, use a residual block after the MLP block.
            input_size (int or None): Input resolution for calculating the relative positional
                parameter size.
        """
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)

        self.window_size = window_size

        self.use_residual_block = use_residual_block
        if use_residual_block:
            from util.residual_block import ResBottleneckBlock
            # Use a residual block with bottleneck channel as dim // 2
            self.residual = ResBottleneckBlock(
                in_channels=dim,
                out_channels=dim,
                bottleneck_channels=dim // 2,
                norm="LN",
                act_layer=act_layer,
            )

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        # Window partition
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)

        x = self.attn(x)
        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        if self.use_residual_block:
            x = self.residual(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        return x


class Fontify(nn.Module):
    """ Masked Autoencoder with VisionTransformer backbone
    """
    def __init__(
             self,
             img_size=224,
             patch_size=16,
             in_chans=3,
             embed_dim=768,
             depth=24,
             num_heads=16,
             mlp_ratio=4.,
             qkv_bias=True,
             drop_path_rate=0.,
             norm_layer=nn.LayerNorm,
             act_layer=nn.GELU,
             use_abs_pos=True,
             use_rel_pos=False,
             rel_pos_zero_init=True,
             window_size=0,
             window_block_indexes=(),
             residual_block_indexes=(),
             use_act_checkpoint=False,
             pretrain_img_size=224,
             pretrain_use_cls_token=True,
             out_feature="last_feat",
             decoder_embed_dim=128,
             loss_func="smoothl1",
             dual_view=False,
             decoder_type="linear",
             ):
        super().__init__()

        self.resize = nn.AdaptiveAvgPool2d((256, 256))
        self.discriminator = Discriminator()
        self.depth = depth
        self.pretrain_use_cls_token = pretrain_use_cls_token
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        self.patch_embed.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        self.segment_token_x = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        self.segment_token_y = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))

        if use_abs_pos:
            # Initialize absolute positional embedding with pretrain image size.
            num_patches = (pretrain_img_size // patch_size) * (pretrain_img_size // patch_size)
            num_positions = (num_patches + 1) if pretrain_use_cls_token else num_patches
            self.pos_embed = nn.Parameter(torch.zeros(1, num_positions, embed_dim), requires_grad=True)
        else:
            self.pos_embed = None

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i in window_block_indexes else 0,
                use_residual_block=i in residual_block_indexes,
                input_size=(img_size[0] // patch_size, img_size[1] // patch_size),
            )
            #if use_act_checkpoint:
            #    block = checkpoint_wrapper(block)
            self.blocks.append(block)

        self._out_feature_channels = {out_feature: embed_dim}
        self._out_feature_strides = {out_feature: patch_size}
        self._out_features = [out_feature]

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)
        self.norm = norm_layer(embed_dim)

        # --------------------------------------------------------------------------

        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_embed = nn.Linear(embed_dim*4, patch_size ** 2 * self.decoder_embed_dim, bias=True)
        self.decoder_pred = nn.Sequential(
                nn.Conv2d(self.decoder_embed_dim, self.decoder_embed_dim, kernel_size=3, padding=1, ),
                LayerNorm2D(self.decoder_embed_dim),
                nn.GELU(),
                nn.Conv2d(self.decoder_embed_dim, 3, kernel_size=1, bias=True),
        )
        #self.decoder_pred = nn.Sequential(
        #    ResidualBlock(self.decoder_embed_dim, self.decoder_embed_dim),
        #    nn.Conv2d(self.decoder_embed_dim, 3, kernel_size=1, bias=True),
        #)
        self.loss_func = loss_func

        torch.nn.init.normal_(self.mask_token, std=.02)
        torch.nn.init.normal_(self.segment_token_x, std=.02)
        torch.nn.init.normal_(self.segment_token_y, std=.02)
        
        # VGG感知损失（只初始化一次，避免重复加载权重）
        self.vgg_loss = VGGPerceptualLoss()
        
        self.apply(self._init_weights)

        # Build the new modules only after the legacy initialization. Off mode
        # consumes no additional RNG values and preserves the old key set.
        if decoder_type not in ("linear", "progressive"):
            raise ValueError(f"unknown decoder_type: {decoder_type}")
        self.decoder_type = decoder_type
        if decoder_type == "progressive":
            self.decoder_embed = None
            self.decoder_pred = None
            self.progressive_decoder = ProgressiveDecoder(embed_dim * 4, patch_size=patch_size)
        self.dual_view = bool(dual_view)
        if self.dual_view:
            if depth != 12:
                raise ValueError("Run B requires the four ViT-Base taps")
            grid_height = img_size[0] // patch_size
            grid_width = img_size[1] // patch_size
            if grid_height != 2 * grid_width:
                raise ValueError("Run B requires two vertically stacked squares")
            from util.dual_loss import DualJietiLoss, InstanceHeadLoss
            from util.dual_view import DualViewFusion, DualViewHead

            self.dual_head = DualViewHead(
                encoder_width=embed_dim, grid_size=grid_width,
            )
            self.dual_fusion = DualViewFusion(encoder_width=embed_dim)
            self.dual_jieti_loss = DualJietiLoss()
            self.dual_head_loss = InstanceHeadLoss()
            self.dual_lambda_full = 0.5
            self.jieti_loss_weight = 1.0
            self.dual_head_weight = 1.0
            self.jieti_w_centroid = 1.0
            self.jieti_w_logsigma = 1.0
            self.jieti_w_shape = 1.0

    def get_dynamic_loss_weights(self, epoch):
        """
        原作者式渐进损失权重（按全局 epoch 直接 warmup，无课程学习阶段）：
            total = recon + style + edge_weight * edge + adv_weight * adv
        edge/adv 按各自起点、warmup 时长和最终权重线性 warmup。
        起点、时长、最终权重可通过实例属性覆盖（getattr 默认值）。
        """
        adv_warmup_epochs = getattr(self, 'adv_warmup_epochs', 8)
        edge_warmup_epochs = getattr(self, 'edge_warmup_epochs', 10)
        warmup_duration = getattr(self, 'loss_warmup_duration', 8)
        adv_weight_final = getattr(self, 'adv_weight_final', 0.4)
        edge_weight_final = getattr(self, 'edge_weight_final', 0.3)

        if epoch < adv_warmup_epochs:
            adv_weight = 0.0
        elif warmup_duration > 0 and epoch < adv_warmup_epochs + warmup_duration:
            progress = (epoch - adv_warmup_epochs) / warmup_duration
            adv_weight = adv_weight_final * progress
        else:
            adv_weight = adv_weight_final

        if epoch < edge_warmup_epochs:
            edge_weight = 0.0
        elif warmup_duration > 0 and epoch < edge_warmup_epochs + warmup_duration:
            progress = (epoch - edge_warmup_epochs) / warmup_duration
            edge_weight = edge_weight_final * progress
        else:
            edge_weight = edge_weight_final

        return adv_weight, edge_weight

    def improved_edge_detection(self, img):
        """
        改进的边缘检测，保护细笔画
        - 使用更温和的梯度计算
        - 添加笔画保护机制
        - 针对中文字体优化
        
        :param img: (Tensor [B, C, H, W]) 输入图像
        :return: (Tensor [B, 1, H, W]) 边缘强度图，值域[0, 1]
        """
        # 1. 转换为灰度图
        if img.shape[1] == 3:
            img_gray = 0.299 * img[:, 0, :, :] + 0.587 * img[:, 1, :, :] + 0.114 * img[:, 2, :, :]
            img_gray = img_gray.unsqueeze(1)  # [B, 1, H, W]
        else:
            img_gray = img

        # 2. 更温和的高斯模糊（减少sigma，保护细笔画）
        kernel_size = 3  # 从5减少到3
        sigma = 0.8      # 从1.4减少到0.8
        x = torch.linspace(-kernel_size // 2 + 1, kernel_size // 2, kernel_size, device=img.device)
        y = torch.linspace(-kernel_size // 2 + 1, kernel_size // 2, kernel_size, device=img.device)
        x, y = torch.meshgrid(x, y, indexing='ij')
        gauss = torch.exp(- (x ** 2 + y ** 2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        gauss = gauss.unsqueeze(0).unsqueeze(0)
        blurred = F.conv2d(img_gray, gauss, padding=kernel_size // 2)

        # 3. 更温和的Sobel算子（保护细笔画）
        sobel_x = torch.tensor([[-0.5, 0, 0.5],    # 从[-1,0,1]改为[-0.5,0,0.5]
                                [-1, 0, 1],
                                [-0.5, 0, 0.5]], dtype=torch.float32, device=img.device).unsqueeze(0).unsqueeze(0)
        sobel_y = torch.tensor([[-0.5, -1, -0.5],
                                [0, 0, 0],
                                [0.5, 1, 0.5]], dtype=torch.float32, device=img.device).unsqueeze(0).unsqueeze(0)

        grad_x = F.conv2d(blurred, sobel_x, padding=1)
        grad_y = F.conv2d(blurred, sobel_y, padding=1)

        # 4. 更温和的梯度幅值计算
        magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        # 5. 笔画保护：使用sigmoid平滑处理
        magnitude = torch.sigmoid(magnitude * 5)  # 放大后sigmoid，保护细笔画
        
        # 6. 自适应归一化（保护细笔画）
        max_val = magnitude.amax(dim=(2, 3), keepdim=True)
        magnitude = magnitude / (max_val + 1e-8)
        
        # 7. 进一步保护细笔画：降低整体强度
        magnitude = magnitude * 0.7  # 降低整体强度

        return magnitude

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_size
        assert imgs.shape[2] == 2 * imgs.shape[3] and imgs.shape[2] % p == 0

        w = imgs.shape[3] // p
        h = w * 2
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * 3))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        imgs: (N, 3, H, W)
        """
        p = self.patch_size
        w = int((x.shape[1]*0.5)**.5)
        h = w * 2
        assert h * w == x.shape[1]
        
        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, w * p))
        return imgs

    def forward_encoder(self, imgs, tgts, bool_masked_pos,
                        return_quadrants=False):
        from util.pixel_mask import corrupt_before_embedding, is_pixel_mask
        if is_pixel_mask(bool_masked_pos, tgts):
            tgts, bool_masked_pos = corrupt_before_embedding(
                tgts, bool_masked_pos, self.patch_size,
            )
        x = self.patch_embed(imgs)
        y = self.patch_embed(tgts)
        batch_size, Hp, Wp, _ = x.size()
        seq_len = Hp * Wp

        mask_token = self.mask_token.expand(batch_size, Hp, Wp, -1)
        # replace the masked visual tokens by mask_token
        w = bool_masked_pos.unsqueeze(-1).type_as(mask_token).reshape(-1, Hp, Wp, 1)
        y = y * (1 - w) + mask_token * w

        # add pos embed w/o cls token
        x = x + self.segment_token_x
        y = y + self.segment_token_y
        if self.pos_embed is not None:
            x = x + get_abs_pos(
                self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2])
            )
            y = y + get_abs_pos(
                self.pos_embed, self.pretrain_use_cls_token, (y.shape[1], y.shape[2])
            )

        merge_idx = 2
        x = torch.cat((x, y), dim=0)  # (B*2,Hp,Wp,E)
        # apply Transformer blocks
        out = []
        quadrants = None
        for idx, blk in enumerate(self.blocks):
            x = blk(x) # (B*2,Hp,Wp,E)
            if idx == merge_idx:
                if return_quadrants:
                    half = Hp // 2
                    if Hp != 2 * Wp:
                        raise ValueError("Dual encoder requires stacked squares")
                    x_stream, y_stream = x.chunk(2, dim=0)
                    quadrants = (
                        x_stream[:, :half], y_stream[:, :half],
                        x_stream[:, half:], y_stream[:, half:],
                    )
                # 局部导入：tests/test_baseline.py 用 AST 单独执行本方法，命名空间里只有 torch
                from util.fusion import fuse_streams
                # fusion_lambda 是推理诊断用的普通属性，不进 state_dict；默认 0.5 即原式
                fusion_lambda = getattr(self, "fusion_lambda", 0.5)
                if return_quadrants and fusion_lambda != 0.5:
                    raise ValueError("Run B fixes fusion_lambda at 0.5")
                x = fuse_streams(x, getattr(self, "fusion_lambda", 0.5))

            if self.depth == 24:
                if idx in [5, 11, 17, 23]:
                    out.append(self.norm(x))
            else:
                if idx in [2, 5, 8, 11]:
                    out.append(self.norm(x))
        if return_quadrants:
            return out, quadrants
        return out
    # (B*2,Hp,Wp,E,4)

    def forward_decoder(self, x, lower_residual=None):
        # predictor projection (B*2,Hp,Wp,E,4)
        x = torch.cat(x, dim=-1)  # (B*2,Hp,Wp,E*4)
        if lower_residual is not None:
            half = x.shape[1] // 2
            if lower_residual.shape != x[:, half:].shape:
                raise ValueError("Dual fusion residual must match lower taps")
            x = torch.cat((x[:, :half], x[:, half:] + lower_residual), 1)
        if getattr(self, "progressive_decoder", None) is not None:
            return self.progressive_decoder(
                x, fp32_head=getattr(self, "fp32_decoder_pred", False)
            )
        x = self.decoder_embed(x)  # (B*2,Hp,Wp,E*4)——>(B*2,Hp,Wp,P^2*64)
        p = self.patch_size
        h, w = x.shape[1], x.shape[2]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.decoder_embed_dim))
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(shape=(x.shape[0], -1, h * p, w * p))

        if getattr(self, "fp32_decoder_pred", False):
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = self.decoder_pred(x.float())
        else:
            x = self.decoder_pred(x) # Bx3xHxW
        return x

    def enable_stroke_regions(self, weights, data_root):
        from stroke_extraction.regions import FrozenStrokeRegions
        self.stroke_regions = FrozenStrokeRegions(weights, data_root)

    def forward_loss(self, imgs, pred, tgts, mask, valid, epoch=0, no_gan=False,
                     voro=None, valid_parts=None, is_jt=None, full_target_rows=None):
        """
        tgts: [N, 3, H, W]
        pred: [N, 3, H, W]
        mask: [N, L], 0 is keep, 1 is remove,
        valid: [N, 3, H, W]
        epoch: 当前训练epoch，用于动态损失权重计算
        voro/valid_parts/is_jt: 结体 loss 的部件划分、有效部件掩码与 JT 标志（可选）
        """
        from util.pixel_mask import expand_mask, is_pixel_mask
        pixel_input = is_pixel_mask(mask, tgts)
        if pixel_input:
            mask = expand_mask(mask, tgts, self.patch_size)
        else:
            mask = mask[:, :, None].repeat(1, 1, self.patch_size**2 * 3)
            mask = self.unpatchify(mask)

        # ignore if the unmasked pixels are all zeros
        imagenet_mean=torch.tensor([0.485, 0.456, 0.406]).to(tgts.device)[None, :, None, None]
        imagenet_std=torch.tensor([0.229, 0.224, 0.225]).to(tgts.device)[None, :, None, None]
        inds_ign = ((tgts * imagenet_std + imagenet_mean) * (1 - 1.*mask)).sum((1, 2, 3)) < 100*3
        if pixel_input and full_target_rows is not None:
            # Native BF masks intentionally hide white background. Only the
            # full-lower draws should use the original patch-mask ignore rule.
            inds_ign = inds_ign & full_target_rows
        if (not pixel_input or full_target_rows is not None) and inds_ign.any():
            valid[inds_ign] = 0.

        # 结体 loss 的拼接图：遮盖区(mask=1)用预测，可见区用 GT。用乘 valid 之前
        # 的几何 remove-mask 构造，避免被忽略样本的置零影响拼接。
        jieti_on = getattr(self, 'jieti_loss_mod', None) is not None and is_jt is not None
        jieti_extra = None
        if jieti_on:
            mask_f = 1. * mask  # mask 为 bool，先转 float 再做拼接
            composite = pred * mask_f + tgts * (1 - mask_f)

        mask = mask * valid

        target = tgts
        from util.pen_loss import pixel_error
        loss = pixel_error(self.loss_func, pred, target)

        if jieti_on:
            # 按样本加权：JT 样本原 loss 乘 α_jt，BF 保持 1。分母沿用原 mask.sum()，
            # 所以 α_jt=1 时与 baseline 逐值相等。
            wj = torch.where(is_jt.to(pred.device).bool(),
                             pred.new_tensor(self.jieti_alpha_jt),
                             pred.new_tensor(1.0))  # (N,)
            wmap = wj.view(-1, 1, 1, 1)
            loss_l1l2 = (loss * mask * wmap).sum() / (mask.sum() + 1e-2)
            # 逐样本不加权重建 L1（遮盖区，不乘 α_jt，与 loss_func/epoch 无关）：
            # 用纯 |pred-target|，与 tools/eval_s_baseline.py 的 S 分母定义一致。
            abs_l1 = (pred - target).abs()
            l1_per_sample = (abs_l1 * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) + 1e-2)
        else:
            loss_l1l2 = (loss * mask).sum() / (mask.sum() + 1e-2)  # mean loss on removed patches


        transform_vgg = transforms.Compose([
            transforms.Resize((224, 224)),
        ])

        with torch.cuda.amp.autocast(enabled=False):
            pred_img = transform_vgg(pred).float()
            target_img = transform_vgg(target).float()
            # 原作者设置：VGG loss 使用 Gram style；content 不进入总 loss。
            if jieti_on:
                # 按样本求 Gram style 再按 α_jt 加权平均（PROGRESS Q10/按样本设权）。
                style_ps = self.vgg_loss(pred_img, target_img, per_sample=True)
                loss_style = (style_ps * wj).mean()
            else:
                loss_style = self.vgg_loss(pred_img, target_img)
            loss_vgg = loss_style
            # Edge Loss

        edge_pred = self.improved_edge_detection(pred)
        edge_target = self.improved_edge_detection(target)
        if jieti_on:
            # 按样本求 edge L1 再按 α_jt 加权平均。
            edge_ps = (edge_pred - edge_target).abs().mean(dim=(1, 2, 3))  # (N,)
            loss_edge = (edge_ps * wj).mean()
        else:
            loss_edge = F.l1_loss(edge_pred, edge_target)

        adv_weight, edge_weight = self.get_dynamic_loss_weights(epoch)
        style_weight = getattr(self, 'style_weight', 1.0)
        loss = loss_l1l2 + style_weight * loss_vgg + edge_weight * loss_edge

        adv_loss = pred.new_tensor(0.0)
        if not no_gan:
            # DDP static_graph requires the set of used parameters to stay fixed.
            # Keep the discriminator branch in the graph even while adv_weight is 0.
            pred_resized = self.resize(pred)
            fake_output = self.discriminator(pred_resized)
            fake_logits = fake_output.squeeze(1)
            real_labels = torch.ones_like(fake_logits)
            adv_loss = F.binary_cross_entropy_with_logits(fake_logits, real_labels)
            loss = loss + adv_weight * adv_loss

        # === 结体结构 loss（只在 JT 样本生效；无 JT 时 J=0 仍进计算图）===
        if jieti_on:
            J, jparts, shield = self.jieti_loss_mod(
                composite, tgts, voro.to(pred.device), valid_parts.to(pred.device),
                is_jt.to(pred.device).bool(),
            )
            loss = loss + self.jieti_w * J
            jieti_extra = {
                "J": J,
                "centroid": jparts["centroid"],
                "logsigma": jparts["logsigma"],
                "shape": jparts["shape"],
                "shield": shield,
                "l1_per_sample": l1_per_sample,
            }

        # === 调试: 打印原作者式固定系数与本 batch 数值贡献 ===
        self._dbg_step = getattr(self, '_dbg_step', 0) + 1
        _rank0 = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
        if _rank0 and self._dbg_step % 50 == 1:
            contribs = {
                "recon": loss_l1l2.detach(),
                "style": loss_style.detach() * loss_style.new_tensor(style_weight),
                "edge": loss_edge.detach() * loss_edge.new_tensor(edge_weight),
                "adv": adv_loss.detach() * adv_loss.new_tensor(adv_weight),
            }
            contrib_total = loss_l1l2.new_tensor(0.0)
            for contrib in contribs.values():
                contrib_total = contrib_total + contrib
            contrib_total = contrib_total.clamp_min(1e-12)
            actual_shares = {name: contribs[name] / contrib_total for name in contribs}

            def scalar(x):
                return float(x.detach().item())

            print(f"[loss-dbg] epoch={epoch} step={self._dbg_step} "
                  f"raw: recon({self.loss_func})={scalar(loss_l1l2):.4f} "
                  f"style={scalar(loss_style):.4f} edge={scalar(loss_edge):.4f} "
                  f"adv={scalar(adv_loss):.4f} | "
                  f"w: recon=1.000 style={style_weight:.3f} "
                  f"edge={edge_weight:.3f} adv={adv_weight:.3f} | "
                  f"contrib: recon={scalar(contribs['recon']):.4f} "
                  f"style={scalar(contribs['style']):.4f} "
                  f"edge={scalar(contribs['edge']):.4f} "
                  f"adv={scalar(contribs['adv']):.4f} | "
                  f"share%: recon={scalar(actual_shares['recon'])*100:.1f} "
                  f"style={scalar(actual_shares['style'])*100:.1f} "
                  f"edge={scalar(actual_shares['edge'])*100:.1f} "
                  f"adv={scalar(actual_shares['adv'])*100:.1f}", flush=True)
            if jieti_extra is not None:
                print(f"[jieti-dbg] epoch={epoch} step={self._dbg_step} "
                      f"J={scalar(jieti_extra['J']):.4f} w={self.jieti_w:.4f} "
                      f"contrib={scalar(jieti_extra['J'])*self.jieti_w:.4f} "
                      f"centroid={scalar(jieti_extra['centroid']):.4f} "
                      f"logsigma={scalar(jieti_extra['logsigma']):.4f} "
                      f"shape={scalar(jieti_extra['shape']):.4f} "
                      f"shield={scalar(jieti_extra['shield']):.0f}", flush=True)
        # === 临时调试结束 ===
        return loss, loss_l1l2, loss_vgg, loss_edge, adv_loss, jieti_extra

    def enable_jieti(self, alpha_jt, w, k_max=4, pool=224, soft_fg="linear",
                     sigmoid_scale=10.0, pred_mass_ratio=0.1,
                     w_centroid=1.0, w_logsigma=1.0, w_shape=1.0):
        """开启结体结构 loss：按样本加权 + 三项结构项。"""
        from util.jieti_loss import JietiLoss
        self.jieti_alpha_jt = alpha_jt
        self.jieti_w = w
        self.jieti_loss_mod = JietiLoss(
            k_max=k_max, pool=pool, soft_fg=soft_fg, sigmoid_scale=sigmoid_scale,
            pred_mass_ratio=pred_mass_ratio, w_centroid=w_centroid,
            w_logsigma=w_logsigma, w_shape=w_shape,
        )

    def enable_dual_losses(self, lambda_full=0.5, jieti_weight=1.0,
                           head_weight=1.0, w_centroid=1.0,
                           w_logsigma=1.0, w_shape=1.0, pool=224,
                           soft_fg="linear", pred_mass_ratio=0.1):
        """Apply run B calibration constants; formal entrypoints validate them."""
        if not getattr(self, "dual_view", False):
            raise ValueError("Dual-view losses require dual_view=True")
        from util.dual_loss import DualJietiLoss

        values = (lambda_full, jieti_weight, head_weight,
                  w_centroid, w_logsigma, w_shape)
        if any(not torch.isfinite(torch.tensor(value)) or value < 0
               for value in values):
            raise ValueError("Dual loss coefficients must be finite/nonnegative")
        self.dual_lambda_full = float(lambda_full)
        self.jieti_loss_weight = float(jieti_weight)
        self.dual_head_weight = float(head_weight)
        self.jieti_w_centroid = float(w_centroid)
        self.jieti_w_logsigma = float(w_logsigma)
        self.jieti_w_shape = float(w_shape)
        device = next(self.parameters()).device
        self.dual_jieti_loss = DualJietiLoss(
            pool=pool, soft_fg=soft_fg, pred_mass_ratio=pred_mass_ratio,
            w_centroid=w_centroid, w_logsigma=w_logsigma, w_shape=w_shape,
        ).to(device)

    def full_target_mask(self, imgs):
        """Upper target visible, lower target completely masked (B, 1568)."""
        height = imgs.shape[-2] // self.patch_size
        width = imgs.shape[-1] // self.patch_size
        if height != 2 * width:
            raise ValueError("Full-mask inference requires stacked squares")
        mask = torch.zeros(
            imgs.shape[0], height, width, dtype=torch.bool, device=imgs.device
        )
        mask[:, height // 2:] = True
        return mask.flatten(1)

    def _dual_full_prediction(self, imgs, tgts, has_jt=None):
        mask = self.full_target_mask(imgs)
        taps, quadrants = self.forward_encoder(
            imgs, tgts, mask, return_quadrants=True,
        )
        features = torch.cat(taps, dim=-1)
        lower = features[:, features.shape[1] // 2:]
        head_outputs = self.dual_head(quadrants, lower)
        residual = self.dual_fusion(head_outputs["layout"], has_jt)
        prediction = self.forward_decoder(taps, lower_residual=residual)
        return prediction, mask, head_outputs

    def is_f1_only_epoch(self, epoch):
        return (getattr(self, "dual_view", False)
                and 0 <= epoch < getattr(self, "f1_only_epochs", 0))

    def _sample_f1_mask(self, mask):
        """Choose full-lower versus the supplied BF/random mask per training pair."""
        probability = getattr(self, "f1_full_probability", 0.1)
        use_full = torch.rand(mask.shape[0], 1, device=mask.device) < probability
        # Both supported grids (native pixels or patches) are flattened row first.
        lower = torch.zeros_like(mask[:1])
        lower[:, mask.shape[1] // 2:] = True
        return torch.where(use_full, lower, mask), use_full[:, 0]

    def predict_full(self, imgs, tgts, mask=None, *, f1_only=None):
        """Infer P_full without any JT labels or instance-matching targets."""
        if f1_only is None:
            f1_only = getattr(self, "checkpoint_f1_only", False)
        full_mask = self.full_target_mask(imgs)
        if mask is not None:
            supplied = mask.flatten(1).to(device=imgs.device, dtype=torch.bool)
            if not torch.equal(supplied, full_mask):
                raise ValueError("Full inference mask must cover the lower half")
        if f1_only or not getattr(self, "dual_view", False):
            pred = self.forward_decoder(
                self.forward_encoder(imgs, tgts, full_mask)
            )
            lower = tgts.shape[2] // 2
            return torch.cat((tgts[:, :, :lower].to(dtype=pred.dtype), pred[:, :, lower:]), dim=2)
        prediction, _, _ = self._dual_full_prediction(imgs, tgts)
        return prediction

    def forward_dual(self, imgs, tgts, mask, valid, epoch, no_gan,
                     dual_targets):
        """Two shared forwards and four losses with static parameter routing."""
        if not no_gan:
            raise ValueError("Run B requires no_gan=True")
        region_teacher = getattr(self, "stroke_regions", None)
        required = {"has_jt", "instance_occupancy", "instance_valid", "instance_classes"}
        if region_teacher is None:
            required.update(("voro", "valid_parts"))
        else:
            required.update(("stroke_reference", "has_bf"))
        if dual_targets is None or required.difference(dual_targets):
            raise ValueError("Dual-view forward requires all instance targets")
        has_jt = dual_targets["has_jt"].to(
            device=imgs.device, dtype=torch.bool
        )
        if has_jt.shape != (imgs.shape[0],):
            raise ValueError("has_jt must have shape (B,)")
        if valid is None:
            valid = torch.ones_like(tgts)
        from util.pen_loss import observe_rgb_inputs
        probe_rgb = (region_teacher is not None and torch.is_grad_enabled()
                     and getattr(self, "measure_rgb_gradients", False))
        with observe_rgb_inputs(self.decoder_pred[-1], probe_rgb) as rgb_inputs:
            pen_taps = self.forward_encoder(imgs, tgts, mask)
            pen_prediction = self.forward_decoder(pen_taps)
            full_prediction, full_mask, head = self._dual_full_prediction(
                imgs, tgts, has_jt,
            )
        # The legacy loss changes its valid argument in place for ignored
        # samples. Independent copies keep both views' loss masks consistent.
        pen_valid, full_valid = valid.clone(), valid.clone()
        if region_teacher is not None:
            from util.pen_loss import BF_WEIGHT, full_glyph_loss, pixel_domain, region_pen_loss
            pen_support = pixel_domain(mask, tgts, self.patch_size)
            pen = region_pen_loss(self, pen_prediction, tgts, pen_support, pen_valid, epoch)
            domains = region_teacher(full_prediction, tgts, dual_targets)
            full = full_glyph_loss(self, full_prediction, tgts, full_valid, domains.bf,
                                   dual_targets["has_bf"], epoch,
                                   bf_extra_domain=getattr(domains, "bf_extra", None),
                                   bf_missing_domain=getattr(domains, "bf_missing", None))
            jieti, jparts, shield = self.dual_jieti_loss(
                full_prediction, tgts, None,
                dual_targets["instance_valid"] & domains.matched, has_jt,
                region_masks=(domains.gen_parts, domains.gt_parts),
            )
        else:
            pen = self.forward_loss(
                imgs, pen_prediction, tgts, mask, pen_valid,
                epoch=epoch, no_gan=True,
            )
            full = self.forward_loss(
                imgs, full_prediction, tgts, full_mask, full_valid,
                epoch=epoch, no_gan=True,
            )
            jieti, jparts, shield = self.dual_jieti_loss(
                full_prediction, tgts, dual_targets["voro"],
                dual_targets["valid_parts"], has_jt,
            )
        head_loss, head_parts = self.dual_head_loss(
            head, dual_targets["instance_occupancy"],
            dual_targets["instance_valid"], dual_targets["instance_classes"],
            has_jt,
        )
        loss = (pen[0] + self.dual_lambda_full * full[0]
                + self.jieti_loss_weight * jieti
                + self.dual_head_weight * head_loss)
        pixel_mask = self.unpatchify(
            full_mask[:, :, None].repeat(1, 1, self.patch_size ** 2 * 3)
        ).to(full_prediction.dtype) * full_valid
        l1 = ((full_prediction - tgts).abs() * pixel_mask).sum((1, 2, 3))
        l1 = l1 / (pixel_mask.sum((1, 2, 3)) + 1e-2)
        extra = {
            "L_pen": pen[0], "L_full": full[0], "J": jieti,
            "L_H": head_loss, "H": head_loss,
            "pen_prediction": pen_prediction.detach(),
            "pen_mask": mask.detach().flatten(1),
            "centroid": jparts["centroid"],
            "logsigma": jparts["logsigma"], "shape": jparts["shape"],
            "j_centroid": jparts["centroid"],
            "j_logsigma": jparts["logsigma"],
            "j_shape": jparts["shape"], "shield": shield,
            "l1_per_sample": l1,
            "head_occupancy_loss": head_parts["occupancy"],
            "head_existence_loss": head_parts["existence"],
            "head_class_loss": head_parts["classification"],
            "head_assignment": head_parts["assignment"],
            "head_matched_slots": head_parts["matched_slots"],
            "head_occupancy_logits": head["occupancy_logits"],
            "head_existence_logits": head["existence_logits"],
            "head_class_logits": head["class_logits"],
            "assignments": head_parts["assignment"].masked_fill(
                ~head_parts["matched_slots"], -1
            ),
            "slot_existence": head["existence_logits"].sigmoid(),
            "slot_occupancy": head["occupancy_logits"].sigmoid().mean((-1, -2)),
            "has_jt": has_jt,
            "matched_count": head_parts["matched_slots"].sum(-1),
            "head_bce": head_parts["bce"],
            "head_dice": head_parts["dice"],
            "head_existence": head_parts["existence"],
            "head_class": head_parts["classification"],
        }
        full_pixel = full[1]
        if region_teacher is not None:
            extra.update(R_pen=pen.pixel, E_pen=pen.edge, S_pen=pen.style,
                         R_global=full.pixel, E_global=full.edge, S_global=full.style,
                         R_BF=full.bf_local, R_BF_extra=full.bf_extra,
                         R_BF_missing=full.bf_missing,
                         R_global_extra=full.global_extra, R_global_missing=full.global_missing,
                         R_BF_extra_boost=full.bf_extra_boost,
                         R_BF_missing_boost=full.bf_missing_boost)
            full_pixel = full.pixel + BF_WEIGHT * full.bf_local
        if probe_rgb:
            from util.pen_loss import rgb_gradient_diagnostics
            second = (self.dual_lambda_full * full.total + self.jieti_loss_weight * jieti
                      + self.dual_head_weight * head_loss)
            extra.update(rgb_gradient_diagnostics(pen.total, second,
                                                  (pen_prediction, full_prediction), rgb_inputs))
        return (
            loss, pen[1] + self.dual_lambda_full * full_pixel,
            pen[2] + self.dual_lambda_full * full[2],
            pen[3] + self.dual_lambda_full * full[3], pen[4],
            self.patchify(full_prediction), full_mask, full_prediction, extra,
        )

    def forward(self, imgs, tgts, bool_masked_pos=None, valid=None, epoch=0, no_gan=False,
                voro=None, valid_parts=None, is_jt=None, dual_targets=None, v7_batch=None):
        if v7_batch is not None:
            if self.dual_view or not no_gan:
                raise ValueError("v7 requires a single-view, no-GAN generator")
            from util.v7_loss import single_forward
            return single_forward(self, imgs, tgts, bool_masked_pos, valid, epoch, v7_batch)
        #imgs = self.tps(imgs)
        #tgts = self.tps(tgts)
        if bool_masked_pos is None:
            bool_masked_pos = torch.zeros((imgs.shape[0], self.patch_embed.num_patches), dtype=torch.bool).to(imgs.device)
        else:
            bool_masked_pos = bool_masked_pos.flatten(1).to(torch.bool)
        full_target_rows = None
        if self.is_f1_only_epoch(epoch):
            if not no_gan:
                raise ValueError("Run B requires no_gan=True")
            bool_masked_pos, full_target_rows = self._sample_f1_mask(bool_masked_pos)
            valid = torch.ones_like(tgts) if valid is None else valid.clone()
            # No per-instance reweighting or layout objective in the F1-only stage.
            voro = valid_parts = is_jt = None
        elif getattr(self, "dual_view", False):
            return self.forward_dual(
                imgs, tgts, bool_masked_pos, valid, epoch, no_gan, dual_targets,
            )
        latent = self.forward_encoder(imgs, tgts, bool_masked_pos)
        pred = self.forward_decoder(latent)  # [N, L, p*p*3]
        loss, loss_l1l2, loss_vgg, loss_edge, adv_loss, jieti_extra = self.forward_loss(
            imgs, pred, tgts, bool_masked_pos, valid, epoch=epoch, no_gan=no_gan,
            voro=voro, valid_parts=valid_parts, is_jt=is_jt, full_target_rows=full_target_rows,
        )
        return (loss, loss_l1l2, loss_vgg, loss_edge, adv_loss,
                self.patchify(pred), bool_masked_pos, pred, jieti_extra)



def vit_large_patch16_input896x448_win_dec64_8glb_sl1(**kwargs):
    drop_path_rate = kwargs.pop("drop_path_rate", 0.1)
    model = Fontify(
        img_size=(896, 448), patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        drop_path_rate=drop_path_rate, window_size=14, qkv_bias=True,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        window_block_indexes=(list(range(0, 2)) + list(range(3, 5)) + list(range(6, 8)) + list(range(9, 11)) + \
                                list(range(12, 14)), list(range(15, 17)), list(range(18, 20)), list(range(21, 23))),
        residual_block_indexes=[], use_rel_pos=True, out_feature="last_feat",
        decoder_embed_dim=64,
        loss_func="smoothl1",
        **kwargs)
    return model

def vit_base_patch16_input896x448_win_dec64_8glb_sl1(**kwargs):
    drop_path_rate = kwargs.pop("drop_path_rate", 0.1)
    model = Fontify(
        img_size=(896, 448), patch_size=16, embed_dim=768, depth=12, num_heads=12,
        drop_path_rate=drop_path_rate, window_size=14, qkv_bias=True,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        window_block_indexes=(list(range(0, 2)) + list(range(3, 5)) + list(range(6, 8)) + list(range(9, 11)) + \
                                list(range(12, 14)), list(range(15, 17)), list(range(18, 20)), list(range(21, 23))),
        residual_block_indexes=[], use_rel_pos=True, out_feature="last_feat",
        decoder_embed_dim=64,
        loss_func="smoothl1",
        **kwargs)
    return model

def get_vit_lr_decay_rate(name, lr_decay_rate=1.0, num_layers=12):
    """
    Calculate lr decay rate for different ViT blocks.
    Args:
        name (string): parameter name.
        lr_decay_rate (float): base lr decay rate.
        num_layers (int): number of ViT blocks.
    Returns:
        lr decay rate for the given parameter.
    """
    layer_id = num_layers + 1
    if name.startswith("backbone"):
        if ".pos_embed" in name or ".patch_embed" in name:
            layer_id = 0
        elif ".blocks." in name and ".residual." not in name:
            layer_id = int(name[name.find(".blocks.") :].split(".")[2]) + 1

    return lr_decay_rate ** (num_layers + 1 - layer_id)
