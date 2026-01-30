import torch
import torch.nn as nn
from torchvision.models import resnet50
from MyDataset import MyDataset
from torchvision import transforms
from PIL import Image
import numpy as np
# 自定义函数，用于裁剪图像左右两侧的纯黑部分
def crop_black_edges(image):
    if isinstance(image, Image.Image):
        image_gray = np.array(image.convert('L'))
    elif isinstance(image, torch.Tensor):
        image_gray = image.squeeze().cpu().numpy() if image.ndim > 2 else image.cpu().numpy()
    else:
        image_gray = image
        if len(image_gray.shape) == 3:  # 处理多通道图像
            image_gray = np.mean(image_gray, axis=2).astype(np.uint8)
    non_black_columns = np.where(np.max(image_gray, axis=0) > 5)[0]
    if len(non_black_columns) == 0:
        return image
    left = non_black_columns[0]
    right = non_black_columns[-1]
    # 裁剪图像
    if isinstance(image, Image.Image):
        return image.crop((left, 0, right, image.height))
    return image[:, left:right]


# 修改 MyDataset 类，使其返回 'image' 和 'PASLabel'
class ModifiedMyDataset(MyDataset):
    def __init__(self,myDataset):
        super().__init__()
        self.dataset=myDataset.dataset
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        image = data['image']
        label = data['PASLabel']
        return [image,label]

transform_resize_only= transforms.Compose([
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize((224,224),antialias=True),
])

# 定义数据预处理
transform_SRC = transforms.Compose([
    # transforms.ToPILImage(),  # 如果图像是 numpy 数组，需要转换为 PIL 图像
    # crop_black_edges,
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize(224,antialias=True),
    transforms.RandomCrop((224, 224), padding=4),  # 随机裁剪
])
transform_centerCrop_only= transforms.Compose([
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize(224,antialias=True),
    transforms.CenterCrop(size=224)
])

transform_RRC = transforms.Compose([
    # transforms.ToPILImage(),  # 如果图像是 numpy 数组，需要转换为 PIL 图像
    # crop_black_edges,
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize((300, 300),antialias=True),
    transforms.RandomCrop((224, 224), padding=4),  # 随机裁剪
    # transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485], std=[0.229])
])

transform_RRC_only = transforms.Compose([
    # transforms.ToPILImage(),  # 如果图像是 numpy 数组，需要转换为 PIL 图像
    # crop_black_edges,
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.RandomCrop((224, 224), padding=4),  # 随机裁剪
    # transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485], std=[0.229])
])
# 引入 Stochastic Depth 模块
from torchvision.ops import StochasticDepth


def get_model_params(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params
# 修改 ResNet50 模型以包含 Stochastic Depth
def modify_resnet_with_stochastic_depth(model, drop_prob=0.1):
    # 先收集需要修改的模块信息
    modules_to_modify = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Sequential):
            modules_to_modify.append((name, module))

    # 遍历收集到的模块信息进行修改
    for name, module in modules_to_modify:
        # 在每个 Bottleneck 块后添加 Stochastic Depth
        stochastic_depth = StochasticDepth(drop_prob, mode='row')
        setattr(module, 'stochastic_depth', stochastic_depth)
        # 重新排列模块顺序
        new_children = list(module.children()) + [stochastic_depth]
        module = nn.Sequential(*new_children)
        setattr(model, name.replace('.', '_'), module)
    return model

def get_model_dataset(dataset:MyDataset,channel=1,num_classes=4):
    model = resnet50()
    model.conv1 = nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    # model = modify_resnet_with_stochastic_depth(model)
    dataset = ModifiedMyDataset(dataset)
    # dataset.setTransform('image',transform_resize_only,'all')
    return model,dataset

def get_model(channel=1,num_classes=4):
    model = resnet50()
    model.conv1 = nn.Conv2d(channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    # 假设 PASLabel 有 4 个类别
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model
if __name__ == "__main__":
    model = resnet50()
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    # 假设 PASLabel 有 4 个类别
    num_classes = 4
    model.fc = nn.Linear(num_ftrs, num_classes)
    print(get_model_params(model))


