# 导入使用到的外部库
import os
import glob
import time
import torch
import numpy as np
from PIL import Image
import random, csv
# 导入使用到的内部python文件
import losses
# from config import args
# import config as config
# from nets.UCTransNet import UCTransNet
# from model import MTUNet
import config_UCrans as config
from config_UCrans import args
# from contrast_test.UCTransNet_32 import UCTransNet

from nets.ADHTransNet_32 import MTUNet

# 创建结果文件夹子函数
def make_dirs():
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

# 将原始的label图像转换为one-hot编码
def mask_to_onehot(mask, palette):
    """
    Converts a segmentation mask (H, W, C) to (H, W, K) where the last dim is a one
    hot encoding vector, C is usually 1, and K is the number of segmented class.
    eg:
    mask:单通道的标注图像
    palette:[[0],[1],[2],[3],[4],[5]]
    """
    semantic_map = []
    for colour in palette:
        equality = np.equal(mask, colour)
        class_map = np.all(equality, axis=-1)
        semantic_map.append(class_map)
    semantic_map = np.stack(semantic_map, axis=-1).astype(np.float32)
    return semantic_map

# 将one-hot编码后的图像转换为原始的label
def onehot_to_mask(mask, palette):
    """
    Converts a mask (H, W, K) to (H, W, C)
    K is the number of segmented class,C is usually 1
    """
    x = np.argmax(mask, axis=-1)
    colour_codes = np.array(palette)
    x = np.uint8(colour_codes[x.astype(np.uint8)])
    return x

# 使用模型对测试集的数据进行分割
def test(fold):

    # 计算测试总时间
    total_time_start = time.time()

    # 打印保存的最好模型
    print(os.path.join(args.checkpoint_path, str(fold) + '_model_best.pth'))

    # 创建分割网络（UNet）并加载训练时最好的模型
    config_vit = config.get_CTranS_config()
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    # UNet = MTUNet()
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    UNet = MTUNet(config_vit, out_ch=2).to(device)
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    UNet.load_state_dict(torch.load(os.path.join(args.checkpoint_path, str(fold) + '_model_best.pth')))
    UNet.to(device)
    UNet.eval()
    # 创建test_dice变量用于计算平均dice
    test_dice = 0
    count = 0
    # 加载测试数据并使用模型进行分割
    # 读取csv文件
    mean_dice=0
    with open(os.path.join(args.csv_dir, str(fold), str(fold) + '_test.csv')) as f:
        reader = csv.reader(f)

        for row in reader:
            img_path, label_path = row
            img_name = os.path.split(img_path)[1]
            img_name_qian = img_name.split('_img_')[0]
            img_name_hou = img_name.split('_img_')[1]

            label_name = os.path.split(label_path)[1]
            label_name_qian = label_name.split('_label_')[0]
            label_name_hou = label_name.split('_label_')[1]
            if img_name_qian == label_name_qian and img_name_hou == label_name_hou:
                # 使用PIL库读入测试图像数据
                img_arr = np.array(Image.open(img_path))
                label_arr = np.array(Image.open(label_path))

                # 将原图归一化至0-1并增加两个维度（Batch_size和通道维度）
                img_max = img_arr.max()
                img_min = img_arr.min()
                img = (img_arr - img_min) / (img_max - img_min)
                img = img[np.newaxis, np.newaxis, ...]

                # 将测试数据放在cuda上执行
                img = torch.from_numpy(img).to(device).float()

                label_arr = np.expand_dims(label_arr, axis=2)

                # 将label进行one-hot编码
                # label_arr_encode = mask_to_onehot(mask=label_arr, palette=[[0], [40], [80], [120], [160]])
                label_arr_encode = mask_to_onehot(mask=label_arr, palette=[[0], [255]])

                # 将通道维度放到最前面的维度上
                label_arr_encode_dim = label_arr_encode.transpose([2, 0, 1])

                # 再第一个轴上加入batch_size维度并转为tensor
                label_arr_encode_batch = label_arr_encode_dim[np.newaxis, ...]
                label = torch.from_numpy(label_arr_encode_batch).to(device).float()

                # 使用模型预测分割标签
                pred_label = UNet(img)

                # 计算测试数据每个分割标签的的dice
                dice1 = losses.dice(pred_label, label, 1)
                # dice2 = losses.dice(pred_label, label, 2)
                # dice3 = losses.dice(pred_label, label, 3)
                # dice4 = losses.dice(pred_label, label, 4)
                # dice = (dice1 + dice2 + dice3 + dice4) / 4
                dice = dice1

                # 得出每一个区域的dice值

                # print(img_id, '\tdice1: ({:.4f})\tdice2: ({:.4f})\tdice3: ({:.4f})\tdice4: ({:.4f})\tmean dice: ({:.4f})'.format(dice1, dice2, dice3, dice4, dice))
                print(img_name, '\t', img_name, '\t',
                      '\tdice1: ({:.4f})\tmean dice: ({:.4f})'.format(
                          dice1, dice))

                # 将每一个被试的dice累加到test_dice便于计算平均dice
                test_dice += float(dice)
                count += 1

                # 保存模型预测出的标签
                # 将batch_size维度删除[1,5,448,160]->[5,448,160]
                pred_label = pred_label.squeeze(0)

                # 将one-hot编码后的label转换为原始的灰度图label[5,448,160]->[1,448,160]
                pred_label = onehot_to_mask(mask=pred_label.cpu().detach().numpy().transpose([1, 2, 0]), palette=[[0], [255]])

                # 将通道维度删除[1,448,160]->[448,160]
                pred_label = np.squeeze(pred_label)

                # 取整
                pred_label = np.uint8(pred_label)

                # 使用PIL库将矩阵转为图像
                pred_label = Image.fromarray(pred_label)

                # 设置保存路径并保存
                save_path = os.path.join(args.result_dir, img_name_qian + '_pred_lab'+img_name_hou+'.png')
                pred_label.save(save_path)

        # 在屏幕上打印平均dice
        test_dice /= count
        print('==============================================fold:', fold, 'mean(DSC):', test_dice)

        # 计算测试总时间
        total_time_end = time.time()
        s = total_time_end - total_time_start
        m = s // 60
        h = m // 60
        rest_m = m - h * 60
        print('Total training time for the code:{}h,{}m'.format(h, rest_m))
        mean_dice = test_dice+mean_dice

        return mean_dice


# 主函数开始
if __name__ == "__main__":

    make_dirs()
    '''
    GPU configuration
    '''
    # GPU的编号
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    GPU_iden = args.gpu
    # 计算GPU的数量
    GPU_num = torch.cuda.device_count()
    print('Number of GPU: ' + str(GPU_num))
    # 获取GPU的名字并循环打印再终端
    for GPU_idx in range(GPU_num):
        GPU_name = torch.cuda.get_device_name(GPU_idx)
        print('     GPU #' + str(GPU_idx) + ': ' + GPU_name)
    # 指定使用GPU还是CPU
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    # torch.cuda.set_device('cuda:0')
    # device = torch.device('cpu')
    # GPU是否能用？
    GPU_avai = torch.cuda.is_available()
    # 打印使用的GPU
    print('Currently using: ' + torch.cuda.get_device_name(GPU_iden))
    print('If the GPU is available? ' + str(GPU_avai))

    fold_acc = []
    fold_mean_dice = 0
    # for i in range (1, args.fold + 1):
    for i in range(1, 11):
        print('test_fold:',i)
        acc = test(i)
        fold_mean_dice += acc

    print('10_fold_mean_dice', acc)
