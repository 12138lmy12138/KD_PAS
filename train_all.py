import torch
import tracemalloc
from Trainer import Trainer
from Hparam import hparam
from MyDataset import MyDataset
import gc
import os
import copy

def train_base(hp:hparam =hparam()):
    Trainer.setSeed(hp.seed)
    print('train base model: ',hp.base_model)
    if hp.base_model=='resnet50':
        from base_model.resnet50  import get_model_dataset
    elif hp.base_model=='mamba':
        from KD_model.mamba  import get_model_dataset
    log_paths = []
    for i in range(hp.fold):
        train_hp=copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root,'output_base',hp.base_model,'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        train_hp.log_path = train_hp.output_dir + '/log.txt'
        log_paths.append(train_hp.log_path)
        dataset = MyDataset.load(train_hp.image_path, train_hp.split_patient_path)
        model, dataset = get_model_dataset( dataset,train_hp.channel,train_hp.num_classes)
        trainer = Trainer(model, dataset, train_hp)
        trainer.start()
        del model, dataset, trainer

def test_base(hp:hparam =hparam()):
    print('test base model: ',hp.base_model)
    if hp.base_model == 'resnet50':
        from base_model.resnet50 import get_model_dataset
    elif hp.base_model == 'mamba':
        from KD_model.mamba import get_model_dataset
    log_paths = []
    for i in range(hp.fold):
        train_hp=copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root,'output_base',hp.base_model,'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        train_hp.log_path = train_hp.output_dir + '/log.txt'
        dataset = MyDataset.load(hp.image_path, hp.split_patient_path)
        for best_model in ['/best_acc_model', '/best_loss_model', '/best_f1_model', '/best_recall_model',
                           '/last_model']:
            train_hp.load_model_path = train_hp.output_dir + best_model + '.pth'
            print(train_hp.load_model_path)
            train_hp.log_path = train_hp.output_dir + best_model + '_test_log.txt'
            model, test_dataset = get_model_dataset( dataset,train_hp.channel,train_hp.num_classes)
            Trainer.test(model, test_dataset, train_hp)
def deep_clean():
    # 清理CUDA内存
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    # 强制进行垃圾回收
    gc.collect()
    gc.garbage.clear()

def train_teacher(mask_keys,key_num,dataset,hp:hparam =hparam()):
    Trainer.setSeed(hp.seed)
    print('train_teacher ',hp.base_model,key_num,mask_keys)
    if hp.base_model=='resnet50':
        from base_model.resnet50_masks  import get_model_dataset
    elif hp.base_model=='mamba':
        from KD_model.mamba  import get_model_dataset
    log_paths = []
    for i in range(4):
        train_hp = copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root,'output_teacher',hp.base_model,str(key_num),'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        train_hp.log_path = train_hp.output_dir + '/log.txt'
        log_paths.append(train_hp.log_path)
        dataset.load_patient(train_hp.split_patient_path)
        model, train_dataset = get_model_dataset(dataset,mask_keys,train_hp.channel,train_hp.num_classes)
        trainer = Trainer(model, train_dataset, train_hp) #+0.7
        trainer.start()
def test_teacher(mask_keys,key_num,dataset,hp:hparam =hparam()):
    Trainer.setSeed(hp.seed)
    print('test_teacher',hp.base_model,key_num,mask_keys)
    if hp.base_model=='resnet50':
        from base_model.resnet50_masks  import get_model_dataset
    elif hp.base_model=='mamba':
        from KD_model.mamba  import get_model_dataset
    log_paths = []
    for i in range(hp.fold):
        train_hp = copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root,'output_teacher',hp.base_model,str(key_num),'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        dataset.load_patient(train_hp.split_patient_path)
        for best_model in ['best_acc_model','best_loss_model','best_f1_model','best_recall_model','last_model']:
            # train_hp.load_model_path = train_hp.output_dir + best_model + '.pth'
            train_hp.load_model_path = os.path.join(hp.output_dir_root, 'output_teacher', hp.base_model, str(key_num),
                                                    'fold_' + str(i), best_model+'.pth')
            print(train_hp.load_model_path)
            train_hp.log_path = train_hp.output_dir + best_model + '_test_log.txt'
            log_paths.append(train_hp.log_path)
            model,test_dataset = get_model_dataset(dataset,mask_keys,train_hp.channel,train_hp.num_classes)
            Trainer.test(model, test_dataset, train_hp)
            del model, test_dataset
def train_student(mask_keys,key_num,dataset,hp:hparam=hparam()):
    Trainer.setSeed(hp.seed)
    Trainer.setSeed(hp.seed)
    print('test_student',hp.base_model,key_num,mask_keys)
    if hp.base_model=='resnet50':
        from KD_model.resnet50_resnet50  import get_model_dataset as get_KD_model_dataset
    elif hp.base_model=='mamba':
        from KD_model.mamba  import get_KD_model_dataset
    log_paths=[]
    for i in range(4):
        train_hp = copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root, 'output_student' , hp.base_model, str(key_num),
                                           'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        train_hp.log_path = train_hp.output_dir + '/log.txt'
        log_paths.append(train_hp.log_path)
        dataset.load_patient(train_hp.split_patient_path)
        train_hp.load_model_path = os.path.join(hp.output_dir_root, 'output_teacher' , hp.base_model, str(key_num),
                                           'fold_' + str(i),'best_acc_model.pth')
        model, train_dataset, criterion, save = get_KD_model_dataset (train_hp, dataset, mask_keys,train_hp.channel,train_hp.num_classes)
        trainer = Trainer(model, train_dataset, train_hp, criterion=criterion, save=save)
        trainer.start()
        del model, train_dataset, trainer
def test_student(mask_keys,key_num,dataset,hp:hparam=hparam()):
    Trainer.setSeed(hp.seed)
    print('test_student',hp.base_model, key_num, mask_keys)
    if hp.base_model == 'resnet50':
        from base_model.resnet50 import get_model_dataset
    elif hp.base_model == 'mamba':
        from KD_model.mamba import get_model_dataset
    log_paths = []
    for i in range(4):
        train_hp = copy.copy(hp)
        train_hp.output_dir = os.path.join(hp.output_dir_root,'output_student',hp.base_model,'fold_' + str(i))
        train_hp.split_patient_path = hp.split_patient_path + 'patients_s_' + str(i + 1) + '.csv'
        dataset.load_patient(train_hp.split_patient_path)
        for best_model in ['best_acc_model', 'best_loss_model', 'best_f1_model', 'best_recall_model','last_model']:
            train_hp.load_model_path = os.path.join(train_hp.output_dir_root,'output_student',train_hp.base_model,str(key_num),'fold_' + str(i),best_model + '.pth')
            print(train_hp.load_model_path)
            train_hp.log_path = train_hp.output_dir + best_model + '_test_log.txt'
            log_paths.append(train_hp.log_path)
            model, test_dataset= get_model_dataset( dataset,channel=train_hp.channel,num_classes=train_hp.num_classes)
            Trainer.test(model, test_dataset, train_hp)
            del model, test_dataset
            gc.collect()

def split(hp:hparam =hparam()):
    Trainer.split_to_4_test(hp)
if __name__ == '__main__':
    split()




