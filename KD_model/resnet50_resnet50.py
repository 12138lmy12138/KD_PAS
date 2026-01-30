import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet50
from torch.utils.data import DataLoader
from base_model import resnet50_masks
from base_model import resnet50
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

# mask_keys=['bladder', 'placenta_accreta', 'placenta', 'uterine_myometrium']
class ModifiedMyDataset(MyDataset):
    def __init__(self,myDataset,mask_keys,isAnalyse=False):
        super().__init__()
        self.dataset=myDataset.dataset
        self.isAnalyse=isAnalyse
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
        if self.isAnalyse:
            return [combined_tensor,image], label, data['analyse_image'],data
        else:
            return [combined_tensor,image],label
class ResNetWithFeatures(nn.Module):
    def __init__(self, base_model:resnet50):
        super().__init__()
        self.base_model = base_model  # 原始ResNet模型
    def forward(self, x):
        # 前向传播至平均池化层
        x = self.base_model.conv1(x)
        x = self.base_model.bn1(x)
        x = self.base_model.relu(x)
        x = self.base_model.maxpool(x)

        x = self.base_model.layer1(x)
        x = self.base_model.layer2(x)
        x = self.base_model.layer3(x)
        x = self.base_model.layer4(x)

        # 捕获平均池化后的输出（特征层）
        avgpool_output = self.base_model.avgpool(x)  # 形状: (N, 2048, 1, 1)
        features = torch.flatten(avgpool_output, 1)  # 展平为 (N, 2048)
        # 全连接层输出（分类结果）
        with torch.no_grad():
            logits = self.base_model.fc(features)  # 形状: (N, 4)
        return features, logits  # 返回特征和分类结果
class KD_model(nn.Module):
    def __init__(self,teacher,student):
        super().__init__()
        self.teacher=ResNetWithFeatures(teacher)
        self.teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False
        student.fc=teacher.fc
        for param in student.fc.parameters():
            param.requires_grad = False
        self.student=ResNetWithFeatures(student)
    def forward(self,input):
        teacher_feat, teacher_logits=self.teacher(input[0])
        student_feat, student_logits=self.student(input[1])
        l2_loss = torch.norm(teacher_feat - student_feat, p=2, dim=1).mean()
        # return teacher_logits,l2_loss
        return student_logits,l2_loss

transform_resize_only= transforms.Compose([
    # lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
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


def save(model, path):
    torch.save(model.student.base_model.state_dict(), path)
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
def get_teacher(hp,mask_keys,channel=1,num_classes=4):
    model =resnet50_masks.get_model(mask_keys)
    dicts = torch.load(hp.load_model_path,weights_only=True)
    model.load_state_dict(dicts)
    return model
def get_student():
    model=resnet50.get_model()
    return model
def criterion(output,label):
    return output[1]
def get_model_dataset(hp,dataset:MyDataset,mask_keys,channel=1,num_classes=4):
    teacher_model=get_teacher(hp,mask_keys,channel=1,num_classes=4)
    student_model=get_student()
    model=KD_model(teacher_model,student_model)
    # model = modify_resnet_with_stochastic_depth(model)
    dataset = ModifiedMyDataset(dataset, mask_keys)
    # dataset.setTransform('image', transform_resize_only,'all')
    # for mask_key in mask_keys:
    #     dataset.setTransform(mask_key, transform_resize_only,'all')
    return model,dataset,criterion,save
if __name__ == "__main__":
    model = resnet50()
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_ftrs = model.fc.in_features
    # 假设 PASLabel 有 4 个类别
    num_classes = 4
    model.fc = nn.Linear(num_ftrs, num_classes)
    print(get_model_params(model))


