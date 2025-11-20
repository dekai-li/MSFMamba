import os
import random
import numpy as np
from PIL import Image, ImageEnhance
from torchvision import transforms
from torch.utils import data
import torch
from scipy.io import loadmat
import yaml
from sklearn.decomposition import PCA
from sklearn import preprocessing


def applyPCA(X, numComponents):
    """
    apply PCA to the image to reduce dimensionality
  """
    newX = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=numComponents, whiten=True)
    newX = pca.fit_transform(newX)
    newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
    return newX

def min_max(x):
    min = np.min(x)
    max = np.max(x)
    return (x - min) / (max - min)

class HXDataset(data.Dataset):
    def __init__(self,hsi, Xdata, hsi_pca,index,gt, windowSize,category=None):
        modes = ['symmetric', 'reflect']
        self.pad = windowSize // 2
        self.windowSize = windowSize 
        
        self.hsi = np.pad(hsi, ((self.pad, self.pad),
                                (self.pad, self.pad), (0, 0)), mode=modes[windowSize%2])
        self.hsi_pca = np.pad(hsi_pca, ((self.pad, self.pad),
                                (self.pad, self.pad), (0, 0)), mode=modes[windowSize % 2])
        if(len(Xdata.shape)==2):
            self.Xdata = np.pad(Xdata, ((self.pad, self.pad),
                                    (self.pad, self.pad)), mode=modes[windowSize%2])
        else:
            self.Xdata = np.pad(Xdata, ((self.pad, self.pad),
                                (self.pad, self.pad), (0, 0)), mode=modes[windowSize % 2])   #(0,0)表示在通道维
        
        self.category=category

        self.pos = index
        self.gt = gt

    def __getitem__(self, index):
        h, w = self.pos[index, :]
        hsi = self.hsi[h: h + self.windowSize, w: w + self.windowSize].astype(np.float64) 
        hsi_pca=self.hsi_pca[h: h + self.windowSize, w: w + self.windowSize].astype(np.float64) 
        Xdata = self.Xdata[h: h + self.windowSize, w: w + self.windowSize].astype(np.float64) 
        
        hsi = transforms.ToTensor()(hsi).float()
        Xdata = transforms.ToTensor()(Xdata).float()
        hsi_pca = transforms.ToTensor()(hsi_pca).float()
        
        if(self.category=='train'):
            if random.random()<0.5:
                t = random.randint(1, 2) 
                hsi=torch.flip(hsi,dims=[-t])
                Xdata=torch.flip(Xdata,dims=[-t])
                hsi_pca=torch.flip(hsi_pca,dims=[-t])    
        
        gt = torch.tensor(self.gt[h, w] - 1).long()
        return hsi, Xdata, hsi_pca, gt,h,w
    def __len__(self):
        return self.pos.shape[0]


def get_loader(dataset, batchsize, num_workers=0, useval=0, pin_memory=True):
    """
    自定义数据加载器，不使用index.mat，按0.01比例划分，每类样本限制在300-1000之间
    验证集每类固定为100个样本
    """
    with open('dataset_info.yaml', 'r') as file:
        data_info = yaml.safe_load(file)
    data_info = data_info[dataset]
    windowSize = data_info['window_size']
    
    # # 修改这部分的索引 - 因为去掉了index.mat，info列表现在只有3个元素
    # # 原来的索引: [0]=gt, [1]=hsi, [2]=index, [3]=sar/lidar
    # # 现在的索引: [0]=gt, [1]=hsi, [2]=sar/lidar
    # gt_path = "/data/" + data_info['info'][0]  # 保持不变
    # hsi_path = "/data/" + data_info['info'][1]  # 保持不变
    # X_path = "/data/" + data_info['info'][2]    # 从[3]改为[2]

    # ========== 新增：获取项目根目录 ==========
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    # 解释：os.path.dirname(__file__) 是当前文件（dataLoader.py）的目录（setting文件夹），
    # 再通过 '..' 跳转到项目根目录（MSFMamba）

    # ========== 修改数据路径为相对路径 ==========
    gt_path = os.path.join(project_root, 'data', data_info['info'][0])
    hsi_path = os.path.join(project_root, 'data', data_info['info'][1])
    X_path = os.path.join(project_root, 'data', data_info['info'][2])
        
    hsi = loadmat(hsi_path)[data_info['keys'][0]]
    Xdata = loadmat(X_path)[data_info['keys'][1]]
    gt = loadmat(gt_path)[data_info['keys'][2]]
    
    # 应用PCA
    hsi_pca = applyPCA(hsi, data_info['pca_num'])
    
    # 标准化处理
    hsi_pca_all = preprocessing.scale(hsi_pca.reshape(np.prod(hsi_pca.shape[:2]), hsi_pca.shape[2]))
    hsi_pca = hsi_pca_all.reshape(hsi_pca.shape[0], hsi_pca.shape[1], hsi_pca.shape[2])
    
    if len(Xdata.shape) == 2:
        Xdata_all = preprocessing.scale(Xdata.reshape(np.prod(Xdata.shape[:2])))
        Xdata = Xdata_all.reshape(Xdata.shape[0], Xdata.shape[1])
    else:
        Xdata_all = preprocessing.scale(Xdata.reshape(np.prod(Xdata.shape[:2]), Xdata.shape[2]))
        Xdata = Xdata_all.reshape(Xdata.shape[0], Xdata.shape[1], Xdata.shape[2])
    
    # 自定义训练集划分 - 按0.01比例，每类300-1000样本
    def create_custom_index(gt):
        labeled_positions = np.where(gt > 0)
        all_index = np.column_stack((labeled_positions[0], labeled_positions[1]))
        all_labels = gt[labeled_positions]
        
        train_index = []
        test_index = []
        val_index = []  # 新增：验证集索引
        unique_classes = np.unique(all_labels)
        unique_classes = unique_classes[unique_classes > 0]
        
        for class_id in unique_classes:
            class_positions = all_index[all_labels == class_id]
            class_count = len(class_positions)
            
            # 计算目标样本数：0.01比例，限制在300-1000之间
            target_count = max(min(int(class_count * 0.01), 100000000000000), 0)
            target_count = min(target_count, class_count)  # 不能超过总样本数
            
            if target_count < class_count:
                # 首先为验证集选择100个样本
                if class_count >= 100:
                    val_indices = np.random.choice(class_count, 100, replace=False)
                    val_index.append(class_positions[val_indices])
                    
                    # 剩余的样本中再选择训练集
                    remaining_indices = np.setdiff1d(np.arange(class_count), val_indices)
                    train_indices = np.random.choice(remaining_indices, 
                                                   min(target_count, len(remaining_indices)), 
                                                   replace=False)
                    train_index.append(class_positions[train_indices])
                    
                    # 剩下的作为测试集
                    test_indices = np.setdiff1d(remaining_indices, train_indices)
                    test_index.append(class_positions[test_indices])
                else:
                    # 如果类别样本数不足100，则全部作为训练集和验证集
                    print(f"警告: 类别 {class_id} 只有 {class_count} 个样本，不足100个")
                    # 将70%作为训练集，30%作为验证集
                    train_count = int(class_count * 0.7)
                    train_indices = np.random.choice(class_count, train_count, replace=False)
                    train_index.append(class_positions[train_indices])
                    
                    remaining_indices = np.setdiff1d(np.arange(class_count), train_indices)
                    val_index.append(class_positions[remaining_indices])
            else:
                # 如果样本数刚好等于目标数，则全部作为训练集
                train_index.append(class_positions)
        
        train_index = np.vstack(train_index) if train_index else np.array([]).reshape(0, 2)
        test_index = np.vstack(test_index) if test_index else np.array([]).reshape(0, 2)
        val_index = np.vstack(val_index) if val_index else np.array([]).reshape(0, 2)
        
        np.random.shuffle(train_index)
        np.random.shuffle(test_index)
        np.random.shuffle(val_index)
        
        return train_index, test_index, val_index
    
    print(f"开始自定义划分 {dataset} 数据集...")
    train_index, test_index, val_index = create_custom_index(gt)
    
    # 如果useval=0，则将验证集合并到测试集中
    if useval == 0:
        test_index = np.vstack([test_index, val_index]) if len(test_index) > 0 and len(val_index) > 0 else test_index if len(test_index) > 0 else val_index
        val_index = test_index
    
    # 所有有标签像素索引
    labeled_positions = np.where(gt > 0)
    all_index = np.column_stack((labeled_positions[0], labeled_positions[1]))
    trntst_index = np.vstack([train_index, test_index]) if len(train_index) > 0 and len(test_index) > 0 else all_index
    
    # 创建数据集（保持原有类名不变）
    HXtrainset = HXDataset(hsi=hsi, Xdata=Xdata, hsi_pca=hsi_pca,
                          index=train_index, gt=gt, windowSize=windowSize, category='train')
    
    HXtestset = HXDataset(hsi=hsi, Xdata=Xdata, hsi_pca=hsi_pca,
                         index=test_index, gt=gt, windowSize=windowSize, category='test')
    
    HXvalset = HXDataset(hsi=hsi, Xdata=Xdata, hsi_pca=hsi_pca,
                        index=val_index, gt=gt, windowSize=windowSize, category='val')
    
    HXtrntstset = HXDataset(hsi=hsi, Xdata=Xdata, hsi_pca=hsi_pca,
                           index=trntst_index, gt=gt, windowSize=windowSize, category='trntst')
    
    HXallset = HXDataset(hsi, Xdata, hsi_pca, all_index, gt, windowSize)
    
    # 创建数据加载器
    train_loader = data.DataLoader(dataset=HXtrainset, batch_size=batchsize, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    
    test_loader = data.DataLoader(dataset=HXtestset, batch_size=batchsize, shuffle=False,
                                num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    
    val_loader = data.DataLoader(dataset=HXvalset, batch_size=batchsize, shuffle=False,
                               num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    
    trntst_loader = data.DataLoader(dataset=HXtrntstset, batch_size=batchsize, shuffle=False,
                                  num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    
    all_loader = data.DataLoader(HXallset, batch_size=batchsize, shuffle=False,
                               pin_memory=pin_memory, num_workers=num_workers)
    
    print(f'训练集样本数: {len(train_index)}')
    print(f'测试集样本数: {len(test_index)}')
    print(f'验证集样本数: {len(val_index)}')
    
    # 统计每类验证集样本数
    val_labels = gt[val_index[:, 0], val_index[:, 1]]
    unique_classes, class_counts = np.unique(val_labels, return_counts=True)
    print("验证集每类样本数:")
    for cls, count in zip(unique_classes, class_counts):
        print(f"  类别 {cls}: {count} 个样本")
    
    full_index = np.array([(i, j) for i in range(gt.shape[0]) for j in range(gt.shape[1])])
    HXfullset = HXDataset(hsi, Xdata, hsi_pca, full_index, gt, windowSize)
    full_loader = data.DataLoader(HXfullset, batch_size=batchsize, shuffle=False,
                                 num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
                                 
    return train_loader, val_loader, test_loader, trntst_loader, all_loader, full_loader, \
           len(train_index), len(val_index), len(test_index), len(trntst_index), gt