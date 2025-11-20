import argparse

parser = argparse.ArgumentParser('The training and evaluation script', add_help=False)
# training set
parser.add_argument('--epoch', type=int, default=200, help='epoch number') #40
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--batchsize', type=int, default=64, help='training batch size')

parser.add_argument('--gpu_id', type=str, default='0', help='the gpu id')
parser.add_argument('--num_work',type=int, default=0)
parser.add_argument('--start_epoch',type=int, default=1)

# training dataset
parser.add_argument('--dataset', type=str, default='Houston2018',help='Augsburg,Houston2018,Berlin,Trento,Houston2013')
parser.add_argument('--useval', type=int, default=0, help='use validation set (0: no, 1: yes)')
parser.add_argument('--save_path', type=str, default='./', help='the path to save models and logs')

# ��Щ��������ֻ������֤��ʱʹ��
parser.add_argument('--best_acc', type=float, default=0, help='not used when no validation')
parser.add_argument('--best_epoch', type=int, default=1, help='not used when no validation')

opt = parser.parse_args()