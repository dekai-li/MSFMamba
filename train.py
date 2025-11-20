import time
import os
import logging
import torch
import torch.nn.functional as F
from setting.dataLoader import get_loader
from setting.utils import compute_accuracy
from setting.utils import create_folder, random_seed_setting
from setting.options import opt
from model.MSFMamba import Net
import yaml
import numpy as np
import utility
from thop import profile  # 新增：用于计算FLOPs和参数

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
random_seed_setting(6)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
GPU_NUMS = torch.cuda.device_count()

save_path = create_folder(opt.save_path + opt.dataset)
current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(time.time()))

log_dir = save_path + './'
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

if not os.path.exists(save_path+'/weight/'):
    os.makedirs(save_path+'/weight/')

logging.basicConfig(filename=log_dir + opt.dataset + current_time + 'log.log',
                    format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                    level=logging.INFO,
                    filemode='a',
                    datefmt='%Y-%m-%d %I:%M:%S %p')

logging.info(f'********************start train!********************')
logging.info(f'Config--epoch:{opt.epoch}; lr:{opt.lr}; batch_size:{opt.batchsize};')

# load data
train_loader, val_loader, test_loader, trntst_loader, all_loader, full_loader, \
train_num, val_num, test_num, trntst_num, gt_data = get_loader(
    dataset=opt.dataset, 
    batchsize=opt.batchsize,
    num_workers=opt.num_work,
    useval=opt.useval, 
    pin_memory=True
)

logging.info(f'Loading data, including {train_num} training images and {test_num} test images')

model = Net(opt.dataset).cuda()

# 新增：计算模型参数和FLOPs
def calculate_model_complexity(model, dataset_name):
    """计算模型参数数量和FLOPs"""
    # 根据数据集创建合适的输入尺寸
    if dataset_name == 'Augsburg':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()  # [batch, 1, pca_num, window, window]
        x_input = torch.randn(1, 4, 11, 11).cuda()  # [batch, sar_channels, window, window]
    elif dataset_name == 'Berlin':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 4, 11, 11).cuda()
    elif dataset_name == 'Houston2018':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 1, 11, 11).cuda()
    elif dataset_name == 'Houston2013':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 1, 11, 11).cuda()
    elif dataset_name == 'Muufl':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 2, 11, 11).cuda()
    elif dataset_name == 'Trento':
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 1, 11, 11).cuda()
    else:
        # 默认尺寸
        hsi_pca_input = torch.randn(1, 1, 30, 11, 11).cuda()
        x_input = torch.randn(1, 4, 11, 11).cuda()
    
    # 计算FLOPs和参数
    flops, params = profile(model, inputs=(hsi_pca_input, x_input))
    flops = flops / 1e9  # 转换为GFLOPs
    
    return flops, params

# 计算模型复杂度
gflops, total_params = calculate_model_complexity(model, opt.dataset)
logging.info(f'Model Parameters: {total_params:,}')
logging.info(f'Model FLOPs: {gflops:.4f} GFLOPs')
print(f'Model Parameters: {total_params:,}')
print(f'Model FLOPs: {gflops:.4f} GFLOPs')

# optimizer
optimizer = torch.optim.Adam(model.parameters(), opt.lr)
criterion = torch.nn.CrossEntropyLoss().cuda()

# 新增：记录时间统计
train_times = []
test_times = []

# train function
def train(train_loader, model, optimizer, epoch, save_path):
    model.train()
    loss_all = 0
    iteration = len(train_loader)
    acc=0
    num=0
    
    epoch_start_time = time.time()  # 记录训练开始时间
    
    for i, (hsi, Xdata, hsi_pca, gt,h,w) in enumerate(train_loader, start=1):
        optimizer.zero_grad()
        hsi = hsi.cuda()
        Xdata = Xdata.cuda()
        hsi_pca = hsi_pca.cuda()
        gt = gt.cuda()
        _ , outputs = model(hsi_pca.unsqueeze(1),Xdata)
        gt_loss = criterion(outputs,gt) 
        loss = gt_loss
        loss.backward()
        optimizer.step()
        loss_all += loss.detach()
        acc += compute_accuracy(outputs , gt) * len(gt)
        num += len(gt)
    
    epoch_end_time = time.time()  # 记录训练结束时间
    epoch_time = epoch_end_time - epoch_start_time
    train_times.append(epoch_time)
    
    loss_avg = loss_all / iteration
    acc_avg = acc / num
    logging.info(f'Epoch [{epoch:03d}/{opt.epoch:03d}], Loss_train_avg: {loss_avg:.4f}, acc_avg:{acc_avg:.4f}, Train Time: {epoch_time:.2f}s')

    if(epoch==opt.epoch): #or epoch==opt.epoch//2):
        torch.save(optimizer.state_dict(),
                save_path+'/weight/' + current_time + opt.dataset + "_optimizer" + "Epoch" + str(epoch) + '.pth')
        torch.save(model.state_dict(), save_path+'/weight/' + current_time + opt.dataset + '_Net_epoch_{}.pth'.format(epoch))

# 删除验证相关的全局变量和test函数
# 新增：最终模型评估函数
def evaluate_final_model(model, test_loader, dataset_name):
    """评估最终模型在测试集上的性能"""
    print("开始评估最终模型在测试集上的性能...")
    test_start_time = time.time()
    
    # 根据数据集选择正确的报告函数
    if dataset_name == 'Houston2018':
        oa, aa, kappa, each_acc = utility.createHouston2018Report(net=model, data=test_loader, device='cuda:0')
    elif dataset_name == 'Houston2013':
        oa, aa, kappa, each_acc = utility.createHouston2013Report(net=model, data=test_loader, device='cuda:0')
    elif dataset_name == 'Augsburg':
        oa, aa, kappa, each_acc = utility.createAugsburgReport(net=model, data=test_loader, device='cuda:0')
    elif dataset_name == 'Berlin':
        oa, aa, kappa, each_acc = utility.createBerlinReport(net=model, data=test_loader, device='cuda:0')
    elif dataset_name == 'Muufl':
        oa, aa, kappa, each_acc = utility.createMuuflReport(net=model, data=test_loader, device='cuda:0')
    elif dataset_name == 'Trento':
        oa, aa, kappa, each_acc = utility.createTrentoReport(net=model, data=test_loader, device='cuda:0')
    else:
        # 对于其他数据集，使用通用报告函数，根据实际类别数调整
        if dataset_name == 'Houston2018':
            class_names = [str(i) for i in range(1, 21)]  # 20 classes
        elif dataset_name == 'Houston2013':
            class_names = [str(i) for i in range(1, 16)]  # 15 classes
        elif dataset_name == 'Augsburg':
            class_names = [str(i) for i in range(1, 8)]   # 7 classes
        elif dataset_name == 'Berlin':
            class_names = [str(i) for i in range(1, 9)]   # 8 classes
        elif dataset_name == 'Muufl':
            class_names = [str(i) for i in range(1, 11)]   # 8 classes
        elif dataset_name == 'Trento':
            class_names = [str(i) for i in range(1, 6)]   # 8 classes
        else:
            # 默认7个类别
            class_names = [str(i) for i in range(1, 8)]
        
        oa, aa, kappa, each_acc = utility.createReport(net=model, data=test_loader, class_names=class_names, device='cuda:0')
    
    test_end_time = time.time()
    test_time = test_end_time - test_start_time
    test_times.append(test_time)
    
    print(f'Final Model Evaluation - OA: {oa:.4f}, AA: {aa:.4f}, Kappa: {kappa:.4f}, Test Time: {test_time:.2f}s')
    logging.info(f'Final Model Evaluation - OA: {oa:.4f}, AA: {aa:.4f}, Kappa: {kappa:.4f}, Test Time: {test_time:.2f}s')
    
    return oa, aa, kappa, each_acc

def print_final_results(best_acc, best_aa, best_kappa, best_each_acc, best_epoch):
    """打印最终结果统计"""
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    
    # 计算平均时间
    avg_train_time = np.mean(train_times) if train_times else 0
    avg_test_time = np.mean(test_times) if test_times else 0
    total_time = time.time() - time_begin
    
    print(f"Dataset: {opt.dataset}")
    print(f"Overall Accuracy (OA): {best_acc:.4f}")
    print(f"Average Accuracy (AA): {best_aa:.4f}")
    print(f"Kappa: {best_kappa:.4f}")
    print(f"Final Epoch: {best_epoch}")
    print(f"Model Parameters: {total_params:,}")
    print(f"Model FLOPs: {gflops:.4f} G")
    print(f"Average Train Time per Epoch: {avg_train_time:.2f}s")
    print(f"Test Time: {test_times[0]:.2f}s" if test_times else "Test Time: N/A")
    print(f"Total Training Time: {total_time:.2f}s")
    
    if best_each_acc is not None:
        print("\nPer-class Accuracy:")
        for i, acc in enumerate(best_each_acc):
            print(f"  Class {i+1}: {acc:.4f}")
    
    print("="*80)
    
    # 记录到日志
    logging.info("\n" + "="*80)
    logging.info("FINAL RESULTS SUMMARY")
    logging.info("="*80)
    logging.info(f"Dataset: {opt.dataset}")
    logging.info(f"Overall Accuracy (OA): {best_acc:.4f}")
    logging.info(f"Average Accuracy (AA): {best_aa:.4f}")
    logging.info(f"Kappa: {best_kappa:.4f}")
    logging.info(f"Final Epoch: {best_epoch}")
    logging.info(f"Model Parameters: {total_params:,}")
    logging.info(f"Model FLOPs: {gflops:.4f} G")
    logging.info(f"Average Train Time per Epoch: {avg_train_time:.2f}s")
    logging.info(f"Test Time: {test_times[0]:.2f}s" if test_times else "Test Time: N/A")
    logging.info(f"Total Training Time: {total_time:.2f}s")
    
    if best_each_acc is not None:
        logging.info("\nPer-class Accuracy:")
        for i, acc in enumerate(best_each_acc):
            logging.info(f"  Class {i+1}: {acc:.4f}")
    
    logging.info("="*80)

if __name__ == '__main__':
    print("Start train...")
    time_begin = time.time()

    # 训练循环，不进行验证
    for epoch in range(opt.start_epoch, opt.epoch + 1):
        train(train_loader, model, optimizer, epoch, save_path)
        time_epoch = time.time()
        print(f"Epoch [{epoch:03d}/{opt.epoch:03d}] completed, Time: {time_epoch - time_begin:.2f}s")
        logging.info(f"Epoch [{epoch:03d}/{opt.epoch:03d}] completed, Time: {time_epoch - time_begin:.2f}s")
    
    # 训练结束后，评估最终模型在测试集上的性能
    print("\n开始评估最终模型...")
    best_acc, best_aa, best_kappa, best_each_acc = evaluate_final_model(model, test_loader, opt.dataset)
    best_epoch = opt.epoch
    
    # 打印最终结果
    print_final_results(best_acc, best_aa, best_kappa, best_each_acc, best_epoch)
    
    # 生成全像素分类图
    print("\n开始生成全像素分类图...")
    logging.info("开始生成全像素分类图...")
    
    # 获取所有像素的索引
    full_indices = np.array([(i, j) for i in range(gt_data.shape[0]) for j in range(gt_data.shape[1])])
    
    try:
        from utility import generate_all_png
        
        # 创建分类图保存路径
        classification_map_dir = os.path.join(save_path, 'classification_maps')
        if not os.path.exists(classification_map_dir):
            os.makedirs(classification_map_dir)
        
        # 生成分类图文件名
        map_filename = f"{opt.dataset}_final_model_epoch_{best_epoch}_OA_{best_acc:.4f}"
        map_save_path = os.path.join(classification_map_dir, map_filename)
        
        # 调用生成函数
        generate_all_png(
            full_loader, 
            model, 
            gt_data, 
            'cuda:0', 
            full_indices, 
            map_save_path
        )
        
        print(f"全像素分类图已保存至: {map_save_path}_all.png")
        logging.info(f"全像素分类图已保存至: {map_save_path}_all.png")
        
    except ImportError as e:
        print(f"无法导入 generate_all_png 函数: {e}")
        logging.error(f"无法导入 generate_all_png 函数: {e}")
    except Exception as e:
        print(f"生成分类图时出错: {e}")
        logging.error(f"生成分类图时出错: {e}")