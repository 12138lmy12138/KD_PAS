import torch
import pandas as pd
from torch.utils.data import Dataset
from typing import Literal,Callable

class MyDataset(Dataset):
    def __init__(self):
        self.dataset=[]
        self.transforms=[]
        self.trainFlag=None
        self.__indexs={
            'train':[],
            'valid':[],
            'test':[]
        }
    def setTrainFlag(self,flag:Literal['train', 'test','valid', None]):
        self.trainFlag=flag
    def addData(self,data):
        self.dataset.append(data)
    def setTransform(self,key,transform: Callable,trainFlag:Literal['train', 'test','valid', 'all']='all'):
        self.transforms.append({
            'key':key,
            'transform':transform,
            'trainFlag':trainFlag
        })
    def __len__(self):
        if(self.trainFlag is None):
            return len(self.dataset)
        else:
            return len(self.__indexs[self.trainFlag])
    def split(self):
        self.__indexs={
            'train':[],
            'valid':[],
            'test':[]
        }
        for i in range(len(self.dataset)) :
            item=self.dataset[i]
            self.__indexs[item['trainFlag']].append(i)
    @classmethod
    def save(cls,dataset: 'MyDataset',path):
        torch.save(dataset, path)
    def load_patient(self,patient_csv):
        patients = pd.read_csv(patient_csv,encoding='gb18030')
        patients['id'] = patients['id'].astype(str)
        for index,row in patients.iterrows():
            id=row['id']
            for i in range(len(self.dataset)):
                if self.dataset[i]['id']==id :
                    for key,value in row.items():
                        self.dataset[i][key]=value
    @classmethod
    def load(cls,image_path: str,
             patient_csv: str=None
             )-> 'MyDataset'  :
        """
        从指定路径加载数据集，并根据条件筛选数据，将 CSV 文件中的信息合并到数据集中。

        参数:
        image_path (str): 存储图像相关数据集的文件路径。
        train_or_test (Literal['train', 'test', None], 可选): 筛选数据的标志，可选值为 'train'、'test' 或 None。
            若不为 None，则只加载对应标志的数据。默认值为 None。
        patient_csv (str, 可选): 包含患者信息的 CSV 文件路径。默认值为 None。若为 None，则不进行信息合并。默认值为 None
        返回:
        MyDataset: 加载并处理后的数据集实例。
        """
        # image_path:只存图像相关的dataset的path，
        with open(image_path, "rb") as f:
            loadDataset = torch.load(f,weights_only=False)
        loadDataset:MyDataset
        if(patient_csv is None ):
            return loadDataset
        patients = pd.read_csv(patient_csv,encoding='gb18030')
        patients['id'] = patients['id'].astype(str)
        for index,row in patients.iterrows():
            id=row['id']
            for i in range(len(loadDataset.dataset)):
                if loadDataset.dataset[i]['id']==id :
                    for key,value in row.items():
                        loadDataset.dataset[i][key]=value

        return loadDataset
    def __getitem__(self, idx):
        if(self.trainFlag is not None):
            idx=self.__indexs[self.trainFlag][idx]
        item = self.dataset[idx]
        if isinstance(item, (dict, list)):
            data = item.copy()
        else:
            data = item
        data:dict
        for t in self.transforms:
            key=t['key']
            trainFlag=t['trainFlag']
            if  data.get(key) is None:
                continue
            if trainFlag=='all' or trainFlag==self.trainFlag:
                data[key]=t['transform'](data[key])
        return data
        # 根据索引返回数据集中的一个样本
if __name__ == "__main__":
    image_path='C:\lzy\projects\pytorch\PAS\exams_since_250711\dataset\MRI四部位分割带标签图100人\代码\制作数据集\output\image_mask_dataset.pkl'
    patient_path='C:\lzy\projects\pytorch\PAS\exams_since_250711\dataset\MRI四部位分割带标签图100人\病人表\patients0716.csv'
    a=MyDataset.load(image_path,None,patient_path)
    print(1)