import torch
import torch.nn as nn
from torchvision.models import resnet50
from MyDataset import MyDataset
from torchvision import transforms
import numpy as np
# 修改 MyDataset 类，使其返回 'image' 和 'PASLabel'
# mask_keys=[ 'placenta']
# mask_keys=['placenta']
# mask_keys=['bladder',  'placenta', 'uterine_myometrium']

class ModifiedMyDataset(MyDataset):
    def __init__(self,myDataset,mask_keys):
        super().__init__()
        self.dataset=myDataset.dataset
        self.mask_keys=mask_keys
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        image = data['image']
        masks=[]
        for mask_key in self.mask_keys:
        # for mask_key in ['placenta_accreta']:
            mask = data[mask_key]
            masks.append(mask)
        image = image
        # 将 masks 转换为 tensor 并添加通道维度
        masks = [mask for mask in masks]
        # 拼接 image 和 masks
        combined_tensor = torch.cat([image] + masks, dim=0)
        label = data['PASLabel']
        # if self.isAnalyse:
        #     return combined_tensor, label, data['analyse_image'],data
        # else:
        return combined_tensor,label


# 定义数据预处理
transform_RRC_only = transforms.Compose([
    # transforms.ToPILImage(),  # 如果图像是 numpy 数组，需要转换为 PIL 图像
    # crop_black_edges,
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.RandomCrop((224, 224), padding=4),  # 随机裁剪
    # transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485], std=[0.229])
])
transform_resize_only= transforms.Compose([
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize((224,224),antialias=True),
])
transform_resize_only_for_analyse = transforms.Compose([
    # 将 numpy 数组转换为 PyTorch 张量，并调整维度顺序为 (C, H, W)
    lambda x: torch.from_numpy(x).permute(2, 0, 1) if isinstance(x, np.ndarray) else x,

    # 调整图像大小
    transforms.Resize((224, 224), antialias=True),
    # 若需要，再将维度顺序调整回 (H, W, C)
    lambda x: x.permute(1, 2, 0)
])
def transform_for_masks(masks):
    for i in range(len(masks)):
        masks[i]=transform_RRC_only(masks[i])

def get_model_dataset(dataset:MyDataset,mask_keys,channel=1,num_classes=4):
    model = resnet50()
    in_channel=len(mask_keys)+channel
    model.conv1 = nn.Conv2d(in_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    dataset = ModifiedMyDataset(dataset,mask_keys) #+0.08
    return model,dataset
def get_model(mask_keys,channel=1,num_classes=4):
    model = resnet50()
    in_channel=len(mask_keys)+channel
    model.conv1 = nn.Conv2d(in_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model