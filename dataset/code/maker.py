import os.path
import sys
import os
import cv2
import numpy as np
import json  # 导入 json 模块
import labelme.utils as utils
import pandas as pd
import torch
from torchvision import transforms
from MyDataset import MyDataset

transform_resize_only= transforms.Compose([
    lambda x: torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray) else x.unsqueeze(0),
    transforms.Resize((224,224),antialias=True),
])
def export_images_from_labelme(json_file_path):
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    img = utils.img_b64_to_arr(data['imageData'])
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    shapes = data['shapes']
    label_name_to_value = {"膀胱":'bladder',"胎盘植入部位":'placenta_accreta',"胎盘植入部分":'placenta_accreta',"胎盘粘连部分":'placenta_accreta',"胎盘":'placenta',"子宫肌层":'uterine_myometrium'}
    obj = {}
    obj['image']=transform_resize_only(img)
    for i in ['bladder','placenta_accreta','placenta','uterine_myometrium']:
        mask=np.zeros(img.shape, dtype=np.uint8)
        flag=False
        for shape in shapes:
            label = label_name_to_value[shape['label']]
            if label==i:
                flag=True
                points = np.array(shape['points'], dtype=np.int32)
                cv2.fillPoly(mask, [points], 1)
        if flag==False and not i=='placenta_accreta':
            print(json_file_path,'缺'+i)
        obj[i]=transform_resize_only(mask)
    for key,value in obj.items():
        obj[key]= torch.FloatTensor(np.array(value))
    return obj
def analysePatient(file,patients):
    patient_id=file.split('_')[0]
    patient=patients[patients['id']==patient_id]
    if(patient.empty):
        print('未找到该病人的PASLabel',patient_id)
        return None
    return patient_id
if __name__ == "__main__":
    output_dir = "../PAS/output"  # 替换为输出目录路径
    patient_path='../PAS/patients0716.csv'
    json_path="../PAS/jsons"
    patients=pd.read_csv(patient_path,encoding='gb18030')
    patients['id']=patients['id'].astype(str)
    imageDataset=MyDataset()
    for file in os.listdir(json_path):
        id=analysePatient(file,patients)
        if(id is None):
            continue
        json_file_path = json_path+'/' + file
        data=export_images_from_labelme(json_file_path)
        data['id']=id
        data['image_id']=file
        imageDataset.addData(data)
    MyDataset.save(imageDataset,output_dir+'/image_mask_dataset_224_224.pkl')