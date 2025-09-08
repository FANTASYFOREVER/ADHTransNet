import argparse
#argparse 模块是 Python 内置的一个用于命令项选项与参数解析的模块，argparse 模块可以让人轻松编写用户友好的命令行接口。通过在程序中定义好我们需要的参数，然后 argparse 将会从 sys.argv 解析出这些参数。argparse 模块还会自动生成帮助和使用手册，并在用户给程序传入无效参数时报出错误信息。

import os
import torch
import time
import ml_collections

## PARAMETERS OF THE MODEL
save_model = True
tensorboard = True
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# use_cuda = torch.cuda.is_available()
seed = 666
# os.environ['PYTHONHASHSEED'] = str(seed)

cosineLR = True # whether use cosineLR or not
# n_channels = 3
n_channels = 1 #通道数量
# n_labels = 1
n_labels = 2#标签数量
# epochs = 2000
epochs=100#训练轮数
img_size =32#图像大小
print_frequency = 1
save_frequency = 5000
vis_frequency = 10
early_stopping_patience = 50

pretrain = False#是否预训练
task_name = 'MoNuSeg' # GlaS MoNuSeg
# task_name = 'GlaS'
learning_rate = 1e-3#学习参数
batch_size = 1#数据批量大小


model_name = 'UCTransNet'
# model_name = 'UCTransNet_pretrain'
parser = argparse.ArgumentParser()
#swin-unet
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                            'full: cache all data, '
                            'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cfg',type=str,default='./configs/swin_tiny_patch4_window7_224_lite.yaml',help='path to config file')
#transunet
parser.add_argument('--img_size', type=int,
                    default=32, help='input patch size of network input')
parser.add_argument('--vit_name', type=str,
                    default='R50-ViT-B_16', help='select one vit model')
parser.add_argument('--vit_patches_size', type=int,
                    default=16, help='vit_patches_size, default is 16')
###
# 加载数据时的参数
parser.add_argument("--csv_dir", type=str, help="csv dir",
                    dest="csv_dir", default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/10_fold/csvs")
#type命令行参数应该被转换成的类型，help参数的帮助信息，当指定为 argparse.SUPPRESS 时表示不显示该参数的帮助信息.
#dest：解析后的参数名称，默认情况下，对于可选参数选取最长的名称，中划线转换为下划线.
#default： 不指定参数时的默认值。

# 公共参数
parser.add_argument("--gpu", type=int, help="gpu id",
                    dest="gpu", default='2')
parser.add_argument("--result_dir", type=str, help="results folder",
                    dest="result_dir", default=r'./10_fold_result_MTUnet')
parser.add_argument("--val_result_dir", type=str, help="val results folder",
                    dest="val_result_dir", default=r'./valResult')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--fold', type=int,dest = 'fold',
                    default=10, help='fold times')

# train时参数
parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir",
                    default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/train_new/img")

parser.add_argument("--train_label_dir", type=str, help="data folder with training vols",
                    dest="train_label_dir",
                    default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/train_new/label")

parser.add_argument("--val_dir", type=str, help="data folder with valuation vols",
                    dest="val_dir",
                    default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/valid_new/img")

parser.add_argument("--valuation_label_dir", type=str, help="data folder with valuation vols",
                    dest="valuation_label_dir",
                    default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/valid_new/label")

parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
parser.add_argument("--n_iter", type=int, help="number of iterations",
                    dest="n_iter", default=200)
parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=16)
parser.add_argument("--n_val_iter", type=int, help="frequency of model saves",
                    dest="n_val_iter", default=1)
parser.add_argument("--model_dir", type=str, help="models folder",
                    dest="model_dir", default=r'./10_fold_Checkpoint_MTUnet')
parser.add_argument("--log_dir", type=str, help="logs folder",
                    dest="log_dir", default=r'./Log')

# test时参数
parser.add_argument("--result_csv_filename", type=str, help="csv dir",
                    dest="result_csv_filename", default=r"test_result_log.csv")
parser.add_argument("--test_dir", type=str, help="test data directory",
                    dest="test_dir",
                    default=r'/media/zhyl/Files/Fantasy/chuiti/6_png32/test_new/img')

parser.add_argument("--test_label_dir", type=str, help="test data directory",
                    dest="test_label_dir",
                    default=r'/media/zhyl/Files/Fantasy/chuiti/6_png32/test_new/label')

parser.add_argument("--checkpoint_path", type=str, help="model weight file",
                    dest="checkpoint_path", default=r"./10_fold_Checkpoint_MTUnet")

# parser.add_argument("--csv_dir", type=str, help="test csv file",
#                     dest="csv_dir", default=r"/media/zhyl/Files/Fantasy/chuiti/6_png32/10_fold/csvs")

def get_CTranS_config():
    config = ml_collections.ConfigDict()
    config.transformer = ml_collections.ConfigDict()
    config.KV_size = 960  # KV_size = Q1 + Q2 + Q3 + Q4
    config.transformer.num_heads  = 4
    config.transformer.num_layers = 4
    config.expand_ratio           = 4  # MLP channel dimension expand ratio
    config.transformer.embeddings_dropout_rate = 0.1
    config.transformer.attention_dropout_rate = 0.1
    config.transformer.dropout_rate = 0
    config.patch_sizes = [16,8,4,2]
    config.base_channel = 64 # base channel of U-Net
    config.n_classes = 4
    return config


args = parser.parse_args()
