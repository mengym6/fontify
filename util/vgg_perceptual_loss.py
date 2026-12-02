import torch
import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class VGG19Feats(torch.nn.Module):
    def __init__(self, requires_grad=False):
        super(VGG19Feats, self).__init__()
        vgg = torchvision.models.vgg19(pretrained=False) #.cuda()
        vgg.load_state_dict(torch.load('vgg19/vgg19-dcbb9e9d.pth', map_location=device))
        # vgg.eval()
        vgg_pretrained_features = vgg.features.eval()
        self.requires_grad = requires_grad
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        for x in range(3): #(3):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(3, 8): #(3, 7):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(8, 13): #(7, 12):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(13, 22): #(12, 21):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(22, 31):#(21, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not self.requires_grad:
            for param in self.parameters():
                param.requires_grad = False


    def forward(self, img):
        conv1_2 = self.slice1(img)
        conv2_2 = self.slice2(conv1_2)
        conv3_2 = self.slice3(conv2_2)
        conv4_2 = self.slice4(conv3_2)
        conv5_2 = self.slice5(conv4_2)
        out = [conv1_2, conv2_2, conv3_2, conv4_2, conv5_2]
        return out


def region_gram(x, mask):
    weights = torch.nn.functional.adaptive_avg_pool2d(mask.float(), x.shape[-2:]).flatten(2)
    flat = x.flatten(2)
    mass = weights.sum(2, keepdim=True).clamp_min(torch.finfo(x.dtype).eps)
    return (flat * weights).bmm(flat.transpose(1, 2)) / (x.size(1) * mass)


def gram(x):
    bs, ch, h, w = x.size()
    f = x.view(bs, ch, w*h)
    f_T = f.transpose(1, 2)
    G = f.bmm(f_T) / (ch * h * w)
    return G

class VGGPerceptualLoss(torch.nn.Module):
    def __init__(self):
        super(VGGPerceptualLoss, self).__init__()
        self.vgg = VGG19Feats().to(device)
        self.criterion = torch.nn.functional.l1_loss
        # 输入已在 dataloader 用 ImageNet mean/std 归一化，forward 中不再重复归一化；
        # 保留这两个 buffer 以兼容旧 checkpoint 的 state_dict（strict 加载不报 unexpected key）
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # conv5 权重从 10/1.5 降到 1/1.5: 原本 conv5 占 content 权重和~86%,
        # 使 content 偏深层语义且裸值~50量级压过其他损失项; 降权后 content
        # 转向浅层边缘/细节(更服务笔锋), 裸值也降到可与 l1l2 同量级标定
        self.weights = [1.0/2.6, 1.0/4.8, 1.0/3.7, 1.0/5.6, 1.0*1/1.5]

    def forward(self, input_img, target_img, return_components=False, per_sample=False, region_mask=None):
        if input_img.shape[1] != 3:
            input_img = input_img.repeat(1, 3, 1, 1)
        if target_img.shape[1] != 3:
            target_img = target_img.repeat(1, 3, 1, 1)

        x_vgg, y_vgg = self.vgg(input_img), self.vgg(target_img)
        if region_mask is not None:
            # Compute features in true image context; count only local feature support.
            style = x_vgg[0].new_zeros(x_vgg[0].shape[0])
            for xf, yf in zip(x_vgg, y_vgg):
                style += (region_gram(xf, region_mask) - region_gram(yf, region_mask)).abs().mean((1, 2))
            return style if per_sample else style.mean()
        if per_sample:
            # 逐样本 Gram style：对每个样本在 (ch,ch) 上求 L1，再累加 5 层。
            # 仅供结体 loss 的按样本加权修正项使用；标量路径不受影响。
            style = x_vgg[0].new_zeros(x_vgg[0].shape[0])
            for xf, yf in zip(x_vgg, y_vgg):
                style = style + (gram(xf) - gram(yf)).abs().mean(dim=(1, 2))
            return style
        loss_style = self.criterion(gram(x_vgg[0]), gram(y_vgg[0]))+\
                     self.criterion(gram(x_vgg[1]), gram(y_vgg[1]))+\
                     self.criterion(gram(x_vgg[2]), gram(y_vgg[2]))+\
                     self.criterion(gram(x_vgg[3]), gram(y_vgg[3]))+\
                     self.criterion(gram(x_vgg[4]), gram(y_vgg[4]))

        if not return_components:
            return loss_style

        loss_cont = self.weights[0] * self.criterion(x_vgg[0], y_vgg[0])+\
                    self.weights[1] * self.criterion(x_vgg[1], y_vgg[1])+\
                    self.weights[2] * self.criterion(x_vgg[2], y_vgg[2])+\
                    self.weights[3] * self.criterion(x_vgg[3], y_vgg[3])+\
                    self.weights[4] * self.criterion(x_vgg[4], y_vgg[4])
        return loss_cont, loss_style
