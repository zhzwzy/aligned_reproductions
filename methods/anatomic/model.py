import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tm
from collections import OrderedDict

class dilationInceptionModule(nn.Module):
    def __init__(self, inplanes, planes):
        super(dilationInceptionModule, self).__init__()
        fnum = int(planes / 4)
        self.temConv1 = nn.Sequential(
            nn.Conv2d(inplanes, fnum, kernel_size=(1, 1), stride=1, padding=0),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.temConv2 = nn.Sequential(
            nn.Conv2d(inplanes, fnum, kernel_size=(3, 3), stride=1, padding=1),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.temConv3 = nn.Sequential(
            nn.Conv2d(inplanes, fnum, kernel_size=(3, 3), stride=1, padding=2, dilation=2),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(inplace=True),
        )
        self.temConv4 = nn.Sequential(
            nn.Conv2d(inplanes, fnum, kernel_size=(3, 3), stride=1, padding=4, dilation=4),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x1 = self.temConv1(x)
        x2 = self.temConv2(x)
        x3 = self.temConv3(x)
        x4 = self.temConv4(x)
        y = torch.cat((x1, x2, x3, x4), 1)
        return y

class fusionVGG19(nn.Module):
    def __init__(self, num_kp=19, img_size=(512, 512)):
        super(fusionVGG19, self).__init__()
        self.landmarksNum = num_kp
        self.img_size = img_size

        # Load pretrained vgg19_bn model features
        model = tm.vgg19_bn(pretrained=True)
        para_list = list(model.features.children())

        # Slice VGG19 BN features
        self.VGG_layer1 = nn.Sequential(*para_list[:14])   # Output: 128 channels, resolution: H/4, W/4
        self.VGG_layer2 = nn.Sequential(*para_list[14:27])  # Output: 256 channels, resolution: H/8, W/8
        self.VGG_layer3 = nn.Sequential(*para_list[27:40])  # Output: 512 channels, resolution: H/16, W/16
        self.VGG_layer4 = nn.Sequential(*para_list[40:])    # Output: 512 channels, resolution: H/32, W/32

        fnum = 64
        self.fnum = fnum
        
        self.f_conv4 = nn.Sequential(
            nn.Conv2d(512, fnum, kernel_size=(1, 1), stride=1, padding=0),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(True),
        )
        self.f_conv3 = nn.Sequential(
            nn.Conv2d(512, fnum, kernel_size=(1, 1), stride=1, padding=0),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(True),
        )
        self.f_conv2 = nn.Sequential(
            nn.Conv2d(256, fnum, kernel_size=(1, 1), stride=1, padding=0),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(True),
        )
        self.f_conv1 = nn.Sequential(
            nn.Conv2d(128, fnum, kernel_size=(1, 1), stride=1, padding=0),
            nn.BatchNorm2d(fnum, track_running_stats=False),
            nn.ReLU(True),
        )

        # Dynamic pooling size based on resolution
        pool_h = img_size[0] // 32
        pool_w = img_size[1] // 32
        in_features = pool_h * pool_w

        self.avgPool = nn.AdaptiveAvgPool2d((pool_h, pool_w))
        self.attentionLayer1 = nn.Sequential(
            nn.Linear(in_features, 128, bias=False),
            nn.BatchNorm1d(1, track_running_stats=False),
            nn.Tanh(),
            nn.Linear(128, self.landmarksNum * 3, bias=False),
            nn.Softmax(dim=0)
        )

        moduleList = []
        for i in range(self.landmarksNum * 3):
            temConv = nn.Conv2d(fnum * 4, 1, kernel_size=(1, 1), stride=1, padding=0)
            moduleList.append(temConv)
        self.moduleList = nn.ModuleList(moduleList)

        self.dilated_block = dilationInceptionModule(fnum * 4, fnum * 4)
        
        self.Upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.Upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.Upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)

    def getAttention(self, bone, fnum):
        # bone shape: (B, C, H, W)
        B = bone.size(0)
        bone_pool = self.avgPool(bone).view(B * fnum, 1, -1) # shape (B * fnum, 1, in_features)
        y = self.attentionLayer1(bone_pool) # shape (B * fnum, 1, landmarksNum * 3)
        y = y.squeeze(1) # shape (B * fnum, landmarksNum * 3)
        y = y.view(B, fnum, -1).permute(2, 0, 1) # shape (landmarksNum * 3, B, fnum)
        return y

    def predictionWithAttention(self, bone, attentions):
        # attentions shape: (num_kp * 3, B, C)
        # bone shape: (B, C, H_feat, W_feat)
        num_feat = attentions.size(0)
        B, C, H, W = bone.shape
        
        attentionMaps = []
        for i in range(num_feat):
            attention = attentions[i] # shape (B, C)
            attention = attention.view(B, C, 1, 1)
            attentionMap = attention * bone * C # shape (B, C, H, W)
            attentionMaps.append(self.moduleList[i](attentionMap)) # shape (B, 1, H, W)
        
        return torch.cat(attentionMaps, dim=1)

    def forward(self, x):
        # Feature extraction
        x = self.VGG_layer1(x)
        f1 = self.f_conv1(x)

        x = self.VGG_layer2(x)
        f2 = self.f_conv2(x)

        x = self.VGG_layer3(x)
        f3 = self.f_conv3(x)

        x = self.VGG_layer4(x)
        f4 = self.f_conv4(x)

        # Pyramidal upsampling & concatenation
        f2 = self.Upsample2(f2)
        f3 = self.Upsample4(f3)
        f4 = self.Upsample8(f4)
        bone = torch.cat((f1, f2, f3, f4), 1)

        # Attentive Feature Pyramid Fusion
        bone = self.dilated_block(bone)
        
        # Calculate attention
        attention = self.getAttention(bone, self.fnum * 4)
        
        # Predict heatmaps + offset maps
        y = self.Upsample4(self.predictionWithAttention(bone, attention))
        
        return [y]
