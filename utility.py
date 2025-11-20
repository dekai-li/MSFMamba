import numpy as np
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from operator import truediv
import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import logging
import time
from sklearn.preprocessing import StandardScaler,MinMaxScaler


def AA_andEachClassAccuracy(confusion_matrix):
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc

    
def createBerlinReport(net, data, device):
    # Berlin - 8 classes
    class_names = [str(i) for i in range(1, 9)]
    return createReport(net, data, class_names, device)
def createHouston2018Report(net, data, device):
    # Houston2018 - 20 classes
    class_names = [str(i) for i in range(1, 21)]
    return createReport(net, data, class_names, device)

def createHouston2013Report(net, data, device):
    # Houston2013 - 15 classes
    class_names = [str(i) for i in range(1, 16)]
    return createReport(net, data, class_names, device)

def createAugsburgReport(net, data, device):
    # Augsburg - 7 classes
    class_names = ['1', '2', '3', '4', '5', '6', '7']
    return createReport(net, data, class_names, device)

def createMuuflReport(net, data, device):
    # Muufl - 11 classes
    class_names = [str(i) for i in range(1, 12)]
    return createReport(net, data, class_names, device)

def createTrentoReport(net, data, device):
    # Muufl - 6 classes
    class_names = [str(i) for i in range(1, 7)]
    return createReport(net, data, class_names, device)

def createReport(net, data, class_names, device):
    net.eval()
    count = 0
    for hsi, x, hsi_pca, test_labels,h,w in data:
        hsi=hsi.cuda(device)
        hsi_pca = hsi_pca.to(device)
        x = x.to(device)
        _ , outputs = net(hsi_pca.unsqueeze(1), x)
        outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
        if count == 0:
            y_pred = outputs
            y_true = test_labels
            count = 1
        else:
            y_pred = np.concatenate((y_pred, outputs))
            y_true = np.concatenate((y_true, test_labels))

    classification = classification_report(
        y_true, y_pred, target_names=class_names, digits=4)
    confusion = confusion_matrix(y_true, y_pred)
    oa = accuracy_score(y_true, y_pred)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_true, y_pred)

    classification = str(classification)
    confusion = str(confusion)
    oa = oa * 100
    each_acc = each_acc * 100
    aa = aa * 100
    kappa = kappa * 100

    logging.info(f'\n{classification}')
    logging.info(f'Overall accuracy (%) {oa:.4f}')
    logging.info(f'Average accuracy (%) {aa:.4f}')
    logging.info(f'Kappa accuracy (%) {kappa:.4f}')
    logging.info(f'\n{confusion}')
    
    return oa, aa, kappa, each_acc
def classification_map(map, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1] * 2.0 / dpi,
                        ground_truth.shape[0] * 2.0 / dpi)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)
    ax.imshow(map)
    fig.savefig(save_path, dpi=dpi)
    return 0
def list_to_colormap(x_list):
    # 使用上传代码中的颜色映射
    # 2018houston
    palette = np.array([
            [0, 0, 0],  # 0: 黑色背景
            [50, 205, 49],  # 1
            [173, 255, 48],  # 2
            [0, 128, 127],  # 3: 绿色
            [33, 139, 34],  # 4: 蓝色
            [45, 79, 78],  # 5
            [139, 69, 18],  # 6
            [0, 255, 254],  # 7
            [255, 255, 255],  # 8
            [210, 211, 211],# 9
            [254, 0, 0],# 10
            [169, 169, 169],# 11
            [105, 105, 105],# 12
            [139, 1, 1],# 13
            [199, 100, 0],# 14
            [254, 165, 0],# 15
            [255, 255, 0],# 16
            [219, 165, 33],# 17
            [254, 0, 253],# 18
            [0, 1, 252],# 19
            [62, 224, 206],# 20
        ], dtype=np.float32) / 255.0
    #berlin
    # palette = np.array([
    # [0, 0, 0],
    # [25, 163, 24],  # 1
    # [217, 215, 216],  # 2
    # [216, 89, 90],  # 3: 绿色
    # [0, 204, 51],  # 4: 蓝色
    # [205, 152, 51],  # 5: 黄色
    # [245, 231, 2],  # 6: 洋红色
    # [203, 102, 204],  # 7: 青色
    # [0, 53, 255],  # 8: 橙褐色
    # ], dtype=np.float32) / 255.0
    '''palette = np.array([
        [0, 0, 0],  # 0: 黑色背景
        [255, 0, 0],  # 1: 红色
        [0, 255, 0],  # 2: 绿色
        [0, 0, 255],  # 3: 蓝色
        [255, 255, 0],  # 4: 黄色
        [255, 0, 255],  # 5: 洋红色
        [0, 255, 255],  # 6: 青色
        [200, 100, 0],  # 7: 橙褐色
        [0, 200, 100],  # 8: 青绿色
        [100, 0, 200],  # 9: 紫色
        [200, 0, 100],  # 10: 紫红色
        [100, 200, 0],  # 11: 黄绿色
        [0, 100, 200],  # 12: 深蓝色
        [150, 75, 75],  # 13: 棕红色
        [75, 150, 75],  # 14: 草绿色
        [75, 75, 150],  # 15: 蓝紫色
        [255, 100, 100],  # 16: 浅红色
        [100, 255, 100],  # 17: 浅绿色
        [100, 100, 255],  # 18: 浅蓝色
        [255, 150, 75],  # 19: 橙色
        [75, 255, 150],  # 20: 薄荷绿
        [150, 75, 255],  # 21: 紫罗兰色
        [50, 50, 50],  # 22: 深灰色
        [100, 100, 100],  # 23: 中灰色
        [150, 150, 150],  # 24: 浅灰色
        [200, 200, 200],  # 极速: 亮灰色
        [250, 250, 250],  # 26: 近白色
        [100, 0, 0],  # 27: 暗红色
        [200, 0, 0],  # 28: 中红色
        [0, 100, 0],  # 29: 暗绿色
        [0, 200, 0],  # 30: 中绿色
        [100, 0, 100],  # 31: 暗蓝色
        [0, 0, 200],  # 32: 中蓝色
        [100, 100, 0],  # 33: 暗黄色
        [200, 200, 100],  # 34: 中黄色
        [100, 0, 100],  # 35: 暗洋红
        [200, 0, 200],  # 36: 中洋红
        [0, 100, 100],  # 37: 暗青色
        [0, 200, 200]  # 38: 中青色
    ], dtype=np.float32) / 255.0'''

    default_color = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    x_flat = x_list.astype(np.int64).ravel()
    rgb = np.tile(default_color, (x_flat.size, 1))  # 先填白色
    valid = (x_flat >= 0) & (x_flat < len(palette))  # 合法索引
    rgb[valid] = palette[x_flat[valid]]
    return rgb.reshape(*x_list.shape, 3)
       
def generate_all_png(all_iter, net, gt_hsi, device, all_indices, path):
    pred_test = []
    net.eval()
    
    with torch.no_grad():
        for batch in all_iter:
            hsi, Xdata, hsi_pca, gt_batch, h_batch, w_batch = batch
            
            hsi_pca = hsi_pca.to(device)
            Xdata = Xdata.to(device)
            
            _, outputs = net(hsi_pca.unsqueeze(1), Xdata)
            
            pred_test.extend(outputs.cpu().argmax(axis=1).detach().numpy())

    # 将预测标签+1，使其与GT标签范围一致（因为训练时标签减1，所以这里加1回到原始标签）
    pred_test = np.array(pred_test) + 1

    # 创建一个与原始图像同样大小的数组，用于存储预测结果
    pred_map = np.zeros_like(gt_hsi, dtype=np.int64)
    
    # 将预测结果按照索引填充到pred_map中
    # 注意：all_indices是整个图像的所有坐标，顺序与预测结果一致
    for idx, (h, w) in enumerate(all_indices):
        pred_map[h, w] = pred_test[idx]

    # 生成分类图
    rgb_pred = list_to_colormap(pred_map)
    rgb_gt = list_to_colormap(gt_hsi)

    classification_map(rgb_pred, gt_hsi, 300, path + '_all.png')
    classification_map(rgb_gt, gt_hsi, 300, path + '_all_gt.png')

    print('------全像素分类图生成成功-------')