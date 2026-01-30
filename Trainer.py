import gc
import sys

import torch
import torch.nn as nn
import torch.optim as optim
# from memory_profiler import profile
from Hparam import hparam
from MyDataset import MyDataset
from skmultilearn.model_selection import iterative_train_test_split
from sklearn.model_selection import train_test_split
import os
import pandas as pd
import numpy as np
import random
from sklearn import metrics
import datetime

class Logger(object):
    def __init__(self, log_file_path):
        self.terminal = os.sys.stdout
        self.log = open(log_file_path, "w")

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()
    def close(self):
        self.log.close()
        # 恢复原始标准输出
        sys.stdout = self.terminal
    def flush(self):
        pass

class Trainer:
    #@profile
    def __init__(self,model=None,dataset=None,hp:hparam=None,optimizer=None,criterion=None,save=None):
        self.dataset=dataset
        self.save=save
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model:nn.Module
        self.model = model.to(self.device)
        self.criterion=criterion
        self.optimizer=optimizer
        if hp is None:
            hp=hparam()
        self.hp=hp
    @classmethod
    def test(cls,model,dataset:MyDataset,hp:hparam,criterion=None):
        if not os.path.exists(hp.output_dir):
            os.makedirs(hp.output_dir)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        logger=Logger(hp.log_path)
        os.sys.stdout = logger
        now = datetime.datetime.now()
        now=now.strftime("%Y-%m-%d %H:%M:%S")
        print('time',now)
        dataset.split()
        dataset.setTrainFlag('test')
        dicts = torch.load(hp.load_model_path, weights_only=True)
        model.load_state_dict(dicts,strict=True)
        model.eval()
        model.to(device)
        val_loader = torch.utils.data.DataLoader(dataset,
                                                  batch_size=1,
                                                  shuffle=False,
                                                  drop_last=False
                                                  )
        running_loss = 0.0
        val_preds = []
        val_labels = []
        if criterion==None:
            criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for sample in val_loader:
                inputs=sample[0]
                if isinstance(inputs, list):
                    for i in range(len(inputs)):
                        inputs[i] = inputs[i].to(device)
                else:
                    inputs = inputs.to(device)
                labels = sample[1].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                if isinstance(outputs, tuple):
                    _, preds = torch.max(outputs[0], 1)
                else:
                    _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels.cpu().tolist())
        # 计算验证损失
        val_loss = running_loss / len(val_loader)
        # 计算验证准确率和混淆矩阵
        val_acc = metrics.accuracy_score(val_labels, val_preds)
        val_conf_matrix = metrics.confusion_matrix(val_labels, val_preds)
        val_f1 = metrics.f1_score(val_labels, val_preds, average='macro')
        val_precision=metrics.precision_score(val_labels,val_preds, average='macro')
        val_recall = metrics.recall_score(val_labels, val_preds,average='macro')
        print(f'Test\nLoss:{val_loss:.4f}\nAcc:{val_acc:.4f}\nF1:{val_f1:.4f}\nPrecision:{val_precision:.4f}\nRecall:{val_recall:.4f}')
        print(f'Test Confusion Matrix:\n{val_conf_matrix}')
        logger.close()
        return val_loss,val_acc

    def valid(self,dataset:MyDataset,val_loader,model):
        dataset.setTrainFlag('valid')
        model.eval()
        running_loss = 0.0
        val_preds = []
        val_labels = []
        criterion=self.criterion
        # criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for sample in val_loader:
                inputs=sample[0]
                if isinstance(inputs, list):
                    for i in range(len(inputs)):
                        inputs[i] = inputs[i].to(self.device)
                else:
                    inputs = inputs.to(self.device)
                labels = sample[1].to(self.device)
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                if isinstance(outputs, tuple):
                    _, preds = torch.max(outputs[0], 1)
                else:
                    _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels.cpu().tolist())
        val_loss = running_loss / len(val_loader)
        val_acc = metrics.accuracy_score(val_labels, val_preds)
        val_conf_matrix = metrics.confusion_matrix(val_labels, val_preds)
        val_f1 = metrics.f1_score(val_labels, val_preds, average='macro')
        val_precision=metrics.precision_score(val_labels,val_preds, average='macro')
        val_recall = metrics.recall_score(val_labels, val_preds,average='macro')
        print(f'Test\nLoss:{val_loss:.4f}\nAcc:{val_acc:.4f}\nF1:{val_f1:.4f}\nPrecision:{val_precision:.4f}\nRecall:{val_recall:.4f}')
        print(f'Validation Confusion Matrix:\n{val_conf_matrix}')
        return val_loss,val_acc,val_f1,val_precision,val_recall
    def save_model(self,model,path):
        if self.save==None:
            torch.save(model.state_dict(), path)
        else:
            self.save(model,path)
    def train_epoch(self,dataset:MyDataset,train_dataloader,model,optimizer,criterion):
        dataset.setTrainFlag('train')
        model.train()
        running_loss = 0.0
        train_preds = []
        train_labels = []

        for sample in train_dataloader:
            sample:dict
            inputs =sample[0]
            labels=sample[1]
            if isinstance(inputs, list):
                for i in range(len(inputs)):
                    inputs[i]=inputs[i].to(self.device)
            else:
                inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            optimizer.zero_grad()
            outputs=model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if isinstance(outputs, tuple):
                _, preds = torch.max(outputs[0], 1)
            else:
                _, preds = torch.max(outputs, 1)
            train_preds.extend(preds.cpu().tolist())
            train_labels.extend(labels.cpu().tolist())
            torch.cuda.empty_cache()
            gc.collect()
        # 计算训练损失
        train_epoch_loss = running_loss / len(train_dataloader)
        # 计算训练准确率和混淆矩阵
        train_acc = metrics.accuracy_score(train_labels, train_preds)
        train_conf_matrix = metrics.confusion_matrix(train_labels, train_preds)
        train_f1 = metrics.f1_score(train_labels, train_preds, average='macro')
        train_recall = metrics.recall_score(train_labels, train_preds, average='macro')
        train_precision=metrics.precision_score(train_labels,train_preds, average='macro')
        print(f'Train Loss: {train_epoch_loss}, Train Acc: {train_acc:.4f}, Train F1 Score: {train_f1:.4f}\nPrecision:{train_precision:.4f}\nRecall:{train_recall:.4f}')
        print(f'Train Confusion Matrix:\n{train_conf_matrix}')
    @classmethod
    def setSeed(cls,seed):
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况下
        np.random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def start(self):
        if not os.path.exists(self.hp.output_dir):
            os.makedirs(self.hp.output_dir)
        logger=Logger(self.hp.log_path)
        os.sys.stdout = logger
        now = datetime.datetime.now()
        now=now.strftime("%Y-%m-%d %H:%M:%S")
        print('time',now)
        self.dataset: MyDataset
        self.dataset.split()
        self.dataset.setTrainFlag('train')
        self.train_loader = torch.utils.data.DataLoader(self.dataset,
                                                   batch_size=self.hp.train_batch_size,
                                                   shuffle=True,
                                                   # drop_last=True,
                                                   )
        self.dataset.setTrainFlag('valid')
        self.val_loader = torch.utils.data.DataLoader(self.dataset,
                                                 batch_size=1,
                                                 shuffle=False,
                                                 drop_last=False
                                                 )
        if self.criterion is None:
            self.criterion=nn.CrossEntropyLoss()
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.hp.learning_rate)
        best_loss = float('inf')
        best_loss_epoch=0
        best_acc = 0
        best_acc_epoch=0
        best_f1 = 0
        best_f1_epoch=0
        best_precision=0
        best_precision_epoch=0
        best_recall = 0
        best_recall_epoch=0

        patience = self.hp.early_stop_patience
        early_stop_counter = 0

        for i in range(self.hp.epoch):
            print(f'Epoch {i + 1}')
            self.train_epoch(self.dataset, self.train_loader, self.model, self.optimizer, self.criterion)
            val_loss, val_acc,val_f1,val_precision,val_recall = self.valid(self.dataset, self.val_loader, self.model)
            early_stop_flag=False
            if val_loss < best_loss:
                best_loss = val_loss
                best_loss_epoch = i + 1
                print('best_loss', best_loss, 'best_epoch', best_loss_epoch)
                self.save_model(self.model, self.hp.output_dir + '/best_loss_model.pth')
                early_stop_flag=True
            if val_acc > best_acc:
                best_acc = val_acc
                best_acc_epoch = i + 1
                print('best_acc', best_acc, 'best_epoch', best_acc_epoch)
                self.save_model(self.model, self.hp.output_dir + '/best_acc_model.pth')
                early_stop_flag=True
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_f1_epoch = i + 1
                print('best_f1', best_f1, 'best_epoch', best_f1_epoch)
                self.save_model(self.model, self.hp.output_dir + '/best_f1_model.pth')
                early_stop_flag=True
            if val_precision > best_precision:
                best_precision = val_precision
                best_precision_epoch = i + 1
                print('best_precision', best_precision, 'best_epoch', best_precision_epoch)
                self.save_model(self.model, self.hp.output_dir + '/best_precision_model.pth')
                early_stop_flag=True
            if val_recall > best_recall:
                best_recall = val_recall
                best_recall_epoch = i + 1
                print('best_recall', best_recall, 'best_epoch', best_recall_epoch)
                self.save_model(self.model, self.hp.output_dir + '/best_recall_model.pth')
                early_stop_flag=True
            if early_stop_flag:
                early_stop_counter=0
            else:
                early_stop_counter += 1
            print('early_stop_counter',early_stop_counter)
            # 检查是否满足早停条件
            if early_stop_counter >= patience:
                print(f'Early stopping! No improvement in validation loss for {patience} epochs.')
                print('last_epoch',i)
                break
        print('best_loss',best_loss,'best_epoch',best_loss_epoch)
        print('best_acc',best_acc,'best_epoch',best_acc_epoch)
        print('best_f1', best_f1, 'best_epoch', best_f1_epoch)
        print('best_recall', best_recall, 'best_epoch', best_recall_epoch)
        print('best_precision', best_precision, 'best_epoch', best_precision_epoch)
        logger.close()
        self.save_model(self.model, self.hp.output_dir + '/last_model.pth')
        # self.model.to(torch.device("cpu"))
        del self.model
        del self.train_loader
        del self.val_loader
        import gc
        torch.cuda.empty_cache()
        gc.collect()
    @classmethod
    def split_to_4_test(cls, hp: hparam = None):
        # 另分出测试集
        if hp is None:
            hp = hparam()
        if not os.path.exists(hp.split_patient_path):
            os.makedirs(hp.split_patient_path)
        label = hp.label

        df = pd.read_csv(hp.patient_path, encoding='gb18030')
        labels = df[[label]].values
        if not np.issubdtype(labels.dtype, np.integer):
            labels = labels.astype(int)

        # 1. 先把整体 4:1 划分出训练集和测试集
        X_idx = np.arange(len(df)).reshape(-1, 1)

        X_flat = X_idx.flatten()
        y_flat = labels.flatten()

        # 使用train_test_split并设置stratify参数来确保类别比例
        X_train_idx, X_test_idx, _, _ = train_test_split(
            X_flat,
            y_flat,
            test_size=0.2,
            stratify=y_flat,  # 关键参数：确保训练集和测试集具有相同的类别比例
            random_state=hp.seed  # 使用固定随机种子确保可重复性
        )

        # 转换回原来的格式
        X_train_idx = X_train_idx.reshape(-1, 1)
        X_test_idx = X_test_idx.reshape(-1, 1)

        train_idx = [int(i) for i in X_train_idx[:, 0]]
        test_idx  = [int(i) for i in X_test_idx[:, 0]]
        print(test_idx)

        # 2. 在训练集内部做 4 折
        train_df_slice = df.iloc[train_idx].reset_index(drop=True)
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        print(test_labels)
        X_with_index = np.hstack([np.arange(len(train_df_slice)).reshape(-1, 1),
                                  np.ones((len(train_df_slice), 1))])
        fold_size = 0.25
        all_fold_indices = []
        remaining_X = X_with_index
        remaining_y = train_labels

        for _ in range(3):
            X_fold, y_fold, remaining_X, remaining_y = iterative_train_test_split(
                remaining_X.astype(float),
                remaining_y.astype(float),
                test_size=1 - fold_size / (1 - fold_size * len(all_fold_indices))
            )
            fold_indices = [int(i) for i in X_fold[:, 0]]
            all_fold_indices.append(fold_indices)

        last_fold_indices = [int(i) for i in remaining_X[:, 0]]
        all_fold_indices.append(last_fold_indices)

        # 3. 生成 4 份 csv，全部样本，trainFlag 为 train/valid/test
        for i in range(4):
            valid_fold_idx = all_fold_indices[i]          # 训练集内部验证折
            train_fold_idx = []
            for j in range(4):
                if j != i:
                    train_fold_idx.extend(all_fold_indices[j])

            # 复制完整 DataFrame，先全部设为 test，再按需覆盖
            df_copy = df.copy()
            df_copy['trainFlag'] = 'test'                # 先把测试集标出来
            df_copy.loc[train_idx, 'trainFlag'] = 'train'  # 训练集整体
            # 再把验证折改成 valid
            valid_global_idx = [train_idx[k] for k in valid_fold_idx]
            df_copy.loc[valid_global_idx, 'trainFlag'] = 'valid'

            path=os.path.join(hp.split_patient_path,'patients_s_' + str(i + 1)+'.csv')
            df_copy.to_csv(path, encoding='gb18030', index=False)

            print(f"第 {i + 1} 折划分完成：")
            print(f"  总样本数: {len(df_copy)}")
            print(f"  训练集(train): {(df_copy['trainFlag'] == 'train').sum()}")
            print(f"  验证集(valid): {(df_copy['trainFlag'] == 'valid').sum()}")
            print(f"  测试集(test) : {(df_copy['trainFlag'] == 'test').sum()}")
