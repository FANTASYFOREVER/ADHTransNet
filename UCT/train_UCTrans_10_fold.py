# 导入使用到的外部库
import os
import math
import torch
import time
import warnings
import numpy as np
import torch.optim as optim
import torch.utils.data as Data
import glob
from PIL import Image
import random
# 导入使用到的内部python文件


import losses
# import config as config
# from config import args
import config_UCrans as config
from config_UCrans import args
from utils import CosineAnnealingWarmRestarts, WeightedDiceBCE, DiceLoss

from datagenerators_10_fold import train_Dataset, valuation_Dataset
#             model

# from model import MTUNet
# from nets.UCTransNet import UCTransNet   # ours
from nets.MTUNet_32 import MTUNet
# from nets.custom import MTUNet
from contrast_test.UCTransNet_32 import UCTransNet  # contrast UCTrans

from torch.nn.modules.loss import CrossEntropyLoss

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
# 计算模型参数
def count_parameters(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    return params

# 创建模型、log和结果文件夹
def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

# def pred_img(model,val_data):
#     model.eval()
#     for img, label in val_data:
#         img = img.to(device).float()
#         label = label.to(device).float()
#
#         # 获取测试图像数据的路径并放在test_file_lst列表中(1)
#         val_img_file_lst = glob.glob(os.path.join(args.val_dir, '*'))
#         val_label_file_lst = glob.glob(os.path.join(args.valuation_label_dir, '*'))
#         for img_path in val_img_file_lst:
#
#             img_name = os.path.split(img_path)[1]
#
#             img_id = img_name.split("_")[0]
#             img_id1 = img_name[-5:-4]
#
#
#             for label_path in val_label_file_lst:
#
#                 label_name = os.path.split(label_path)[-1]
#
#                 label_id = label_name.split("_")[-2]
#                 label_id1 = label_name[-5:-4]
#
#                 if img_id == label_id and img_id1==label_id1:
#                     pred_label = model(img)
#
#                     pred_label = pred_label.squeeze(0)
#
#                     # 将one-hot编码后的label转换为原始的灰度图label[5,448,160]->[1,448,160]
#                     # pred_label = onehot_to_mask(mask=pred_label.cpu().detach().numpy().transpose([1, 2, 0]),
#                     #                             palette=[[0], [40], [80], [120], [160]])
#                     pred_label = onehot_to_mask(mask=pred_label.cpu().detach().numpy().transpose([1, 2, 0]),
#                                                 palette=[[0], [255]])
#
#                     # 将通道维度删除[1,448,160]->[448,160]
#                     pred_label = np.squeeze(pred_label)
#
#                     # 取整
#                     pred_label = np.uint8(pred_label)
#
#                     # 使用PIL库将矩阵转为图像
#                     pred_label = Image.fromarray(pred_label)
#
#                     # 设置保存路径并保存
#                     save_path = os.path.join(args.val_result_dir, img_id + '_valpred_lab'+img_id1+'.png')
#                     pred_label.save(save_path)

# 验证子函数
def evalute(model, val_data):
    # 将模型放在eval()上执行
    model.eval()
    # 创建val_dice变量用于计算平均dice
    val_dice = 0
    for img, label in val_data:
        # 将待图像及对应的标签放在cuda上并转float类型
        img = img.to(device).float()
        label = label.to(device).float()
        # 清除训练时的梯度,不启用 BatchNormalization 和 Dropout。将BatchNormalization和Dropout置为False
        with torch.no_grad():

            # 使用模型预测分割标签
            pred_label = model(img)

            # 计算验证的dice
            dice1 = losses.dice(pred_label, label, 1)
            # dice2 = losses.dice(pred_label, label, 2)
            # dice3 = losses.dice(pred_label, label, 3)
            # dice4 = losses.dice(pred_label, label, 4)

            # 计算验证集每个受试者的平均dice
            # mean_dice = (dice1 + dice2 + dice3 + dice4)/4
            mean_dice = dice1


            # 计算验证集所有受试者的dice
            val_dice += float(mean_dice)

    # 计算验证集所有受试者的平均dice
    val_dice /= len(val_data)


    # 返回证集所有受试者的平均dice
    return val_dice
def train(fold):
    # 计算训练时间
    start = time.time()

    # 如果没有所需的文件夹，则创建需要的文件夹
    make_dirs()

    # 日志文件
    log_name = 'loss_log_epoch'+ str(args.n_iter) + "_lr" + str(args.lr) + "_fold" + str(args.fold)
    print("log_name: ", log_name)
    f = open(os.path.join(args.log_dir, log_name + ".txt"), "w")


    # 创建分割网络（UNet）
    # UNet = model_resUnet.UNet(in_channels=1).to(device)
    # UNet.train()

    #预训练
    # config_vit = config.get_CTranS_config()#加载参数
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)#向模型中输入参数
    # pretrained_UNet_model_path = "./nets/72.pth"#加载预训练参数
    # pretrained_UNet = torch.load(pretrained_UNet_model_path, map_location='cuda')#加载预训练的模型
    # # pretrained_UNet = pretrained_UNet['state_dict']
    # model2_dict = UNet.state_dict()#加载Unet预训练的模型
    # state_dict = {k: v for k, v in pretrained_UNet.items() if k in model2_dict.keys()}#在加载预训练参数中要减少一些参数
    # print(state_dict.keys())#打印参数量
    # model2_dict.update(state_dict)#更新赞数
    # UNet.load_state_dict(model2_dict)#加载模型
    # UNet.train()#训练模型


    config_vit = config.get_CTranS_config()
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    # UNet = MTUNet().to(device)
    # UNet = UCTransNet(config_vit,n_channels=config.n_channels,n_classes=config.n_labels).to(device)
    UNet = MTUNet(config_vit, out_ch=2).to(device)
    # UNet = UCTransNet(config_vit, n_channels=config.n_channels, n_classes=config.n_labels).to(device)
    # UNet.load_state_dict(torch.load(args.checkpoint_path))
    # UNet.to(device)
    UNet.train()


    # 获取模型参数个数
    print("UNet: ", count_parameters(UNet))

    # 获取全部训练数据及对应的标签
    train_DS = train_Dataset(args.csv_dir, args.train_dir,args.train_label_dir, fold)
    steps_everyepoch = len(train_DS) / args.batch_size
    print("Number of training images: ", len(train_DS))
    train_DL = Data.DataLoader(train_DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)#不能整除的话多余的图像去除。

    # 获取全部验证数据及对应的标签
    val_DS = valuation_Dataset(args.csv_dir,args.val_dir, args.valuation_label_dir, fold)
    print("Number of valuation images: ", len(val_DS))
    val_DL = Data.DataLoader(val_DS, batch_size=1, shuffle=True, num_workers=0, drop_last=True)

    # 设置优化器及损失函数
    opt = optim.Adam(UNet.parameters(), lr=args.lr)
    criterion = losses.DiceMeanLoss()
    # criterion = WeightedDiceBCE(dice_weight=0.5, BCE_weight=0.5)
    # ce_loss = CrossEntropyLoss()
    # dice_loss = DiceLoss(args.num_classes)

    # 开始训练
    best_acc, best_epoch = 0, 0
    for epoch in range(1, args.n_iter + 1):
        for batch_idx, (img, label) in enumerate(train_DL):

            # 加载原图与标签并放在cuda上执行
            img = img.to(device).float()
            label = label.to(device).float()

            # 使用模型预测分割标签
            pred_label = UNet(img)

            # 分割Dice损失函数
            loss = criterion(pred_label, label)
            # loss_ce = ce_loss(outputs, label_batch[:].long())
            # loss_dice = dice_loss(outputs, label_batch[:], softmax=True)
            # loss = loss_dice * 0.5 + loss_ce * 0.5

            # 在终端打印训练内容
            print("Fold:[{}/{}]-----Epoch:[{}/{}]-----Batch_index:[{}/{}]-----".format(fold, args.fold, epoch, args.n_iter, batch_idx + 1, math.ceil(steps_everyepoch)), end="")
            print("loss: %f" % (loss.item()), flush=True)
            print("epoch: %d, step: %d, loss: %f" % (epoch, batch_idx + 1, loss.item()), file=f)

            # 梯度清零与反向传播
            opt.zero_grad()
            loss.backward()
            opt.step()

        # 开始验证
        # 每隔args.n_val_iter验证一次，将最好的模型保存下来
        if epoch % args.n_val_iter == 0:
            val_acc = evalute(UNet, val_DL)
            print('val_dice:', val_acc)
            if val_acc > best_acc:
                best_epoch = epoch
                best_acc = val_acc
                # 保存最好的模型和优化器
                # predimg = pred_img(UNet, val_DL)
                # save_file_name = os.path.join(args.model_dir, '%d.pth' % epoch)

                save_file_name = os.path.join(args.model_dir, str(fold) + '_model_best.pth')
                torch.save(UNet.state_dict(), save_file_name)
                save_optim_name = os.path.join(args.model_dir, str(fold) + '_optimizer_best.pth')
                torch.save(opt.state_dict(), save_optim_name)


    # 在屏幕上打印最好的轮次与最好的验证准确率
    print('best acc:', best_acc, 'bast epoch:', best_epoch)

    # 关闭日志文件
    f.close()

    # 计算训练时间
    end = time.time()
    s = end - start
    m = s // 60
    h = m // 60
    d = h // 24
    rest_h = h - d * 24
    rest_m = m - h * 60
    print('Total training time for the code:{}d,{}h,{}m'.format(d, rest_h, rest_m))

# 主函数开始
if __name__ == "__main__":
    random.seed(args.seed)
    # 用于生成指定随机数
    np.random.seed(args.seed)
    # 为CPU设置种子用于生成随机数，以使得结果是确定的
    torch.manual_seed(args.seed)
    # 为当前 GPU 设置种子用于生成随机数，以使得结果是确定的。
    torch.cuda.manual_seed(args.seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
    '''
    GPU configuration
    '''
    # GPU的编号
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

    # for i in range(1, args.fold+1):
    for i in range(1, 11):
        print('tring fold:',i)
        train(i)

    seed = 666
    torch.manual_seed(seed)
    np.random.seed(seed)

