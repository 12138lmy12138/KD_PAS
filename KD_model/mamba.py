import torch
import torch.nn as nn
from mamba_ssm import Mamba
from torch.nn import LayerNorm
from MyDataset import MyDataset
from Hparam import hparam


class ImageClassificationMamba(nn.Module):
    def __init__(self, input_channels=1, patch_size=16, d_model=512, num_classes=4, depth=6):
        super(ImageClassificationMamba, self).__init__()
        self.patch_size = patch_size
        # 将图像分割为 patch 并进行线性投影
        self.patch_embedding = nn.Conv2d(input_channels, d_model, kernel_size=patch_size, stride=patch_size)
        # Mamba 层
        self.mamba_layers = nn.ModuleList([Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2) for _ in range(depth)])
        self.pooling = nn.AdaptiveAvgPool1d(1)
        # 分类头
        self.classifier = nn.Linear(d_model, num_classes)
        self.layer_norm=LayerNorm(d_model)
    def forward(self, x):
        # 将图像分割为 patch 并进行嵌入
        x = self.patch_embedding(x)  # [B, C, H, W] -> [B, d_model, H', W'](8,512,14,14)
        x = x.flatten(2).transpose(1, 2)  # [B, d_model, H', W'] -> [B, seq_len, d_model](8,196,512)
        # 通过 Mamba 层
        for mamba in self.mamba_layers:
            x = mamba(x)
            x=self.layer_norm(x)
        # 全局平均池化
        x = self.pooling(x.transpose(1, 2)).squeeze(-1)  # [B, d_model, seq_len] -> [B, d_model]
        # 分类
        x = self.classifier(x)
        return x
class MambaWithFeatures(nn.Module):
    def __init__(self, base_model:ImageClassificationMamba):
        super().__init__()
        self.base_model = base_model
    def forward(self, x):
        x = self.base_model.patch_embedding(x)  # [B, C, H, W] -> [B, d_model, H', W']
        x = x.flatten(2).transpose(1, 2)  # [B, d_model, H', W'] -> [B, seq_len, d_model]
        for mamba in self.base_model.mamba_layers:
            x = mamba(x)
            x=self.base_model.layer_norm(x)
        features= self.base_model.pooling(x.transpose(1, 2)).squeeze(-1)  # [B, d_model, seq_len] -> [B, d_model]
        with torch.no_grad():
            logits = self.base_model.classifier(features)
        return features, logits
class KD_model(nn.Module):
    def __init__(self,teacher:ImageClassificationMamba,student:ImageClassificationMamba):
        super().__init__()
        self.teacher=MambaWithFeatures(teacher)
        self.teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False
        student.classifier=teacher.classifier
        for param in student.classifier.parameters():
            param.requires_grad = False
        self.student=MambaWithFeatures(student)
    def forward(self,input):
        teacher_feat, teacher_logits=self.teacher(input[0])
        student_feat, student_logits=self.student(input[1])
        l2_loss = torch.norm(teacher_feat - student_feat, p=2, dim=1).mean()
        # return teacher_logits,l2_loss
        return student_logits,l2_loss
class ModifiedMyDataset(MyDataset):
    def __init__(self,myDataset,mask_keys,is_KD=False):
        super().__init__()
        self.dataset=myDataset.dataset
        self.mask_keys=mask_keys
        self.is_KD=is_KD
    def __getitem__(self, idx):
        data = super().__getitem__(idx)
        image = data['image']
        masks=[]
        for mask_key in self.mask_keys:
            mask = data[mask_key]
            masks.append(mask)
        image = image
        # 将 masks 转换为 tensor 并添加通道维度
        masks = [mask for mask in masks]
        # 拼接 image 和 masks
        combined_tensor = torch.cat([image] + masks, dim=0)
        if data.get('label') is not None:
            label = data['label']
        else:
            label = data['PASLabel']
        # if self.isAnalyse:
        #     return combined_tensor, label, data['analyse_image'],data
        # else:
        if self.is_KD:
            return [combined_tensor,image],label
        else:
            return combined_tensor,label

def get_model(keys=[],channel=1,num_classes=4):
    model = ImageClassificationMamba(input_channels=len(keys)+channel,num_classes=num_classes)
    return model
def get_model_dataset(dataset:MyDataset,keys=[],channel=1,num_classes=4):
    model = ImageClassificationMamba(input_channels=len(keys)+channel,num_classes=num_classes)
    dataset = ModifiedMyDataset(dataset,keys)
    return model,dataset
def get_KD_model_dataset(hp,dataset:MyDataset,mask_keys,channel=1,num_classes=4):
    if hp.load_model_path is None:
        hp.load_model_path='./teacher/'+hp.output_dir+'/best_acc_model.pth'
    teacher_model=get_model(mask_keys,channel=channel,num_classes=num_classes)
    dicts = torch.load(hp.load_model_path,weights_only=True)
    teacher_model.load_state_dict(dicts)
    student_model=get_model(keys=[],channel=channel,num_classes=num_classes)
    model=KD_model(teacher_model,student_model)
    # model = modify_resnet_with_stochastic_depth(model)
    dataset = ModifiedMyDataset(dataset, mask_keys,True)
    def criterion(output, label):
        return output[1]
    def save(model, path):
        torch.save(model.student.base_model.state_dict(), path)
    return model,dataset,criterion,save

