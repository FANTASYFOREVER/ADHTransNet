# 导入加载数据使用到的库
import os
import glob
import random, csv
import numpy as np
from PIL import Image
import torch.utils.data as Data
# 调试数据加载时的参数加载
from config import args
from natsort import natsorted
from data_augmentation import *
from numpy import flip
from scipy.ndimage import rotate

'''
通过继承Data.Dataset，实现将一组Tensor数据对封装成Tensor数据集
至少要重载__init__，__len__和__getitem__方法
'''

# 创建训练数据加载的子类
class train_Dataset(Data.Dataset):
    def __init__(self, root, img_path, label_path, fold):
        super(train_Dataset, self).__init__()
        # 初始化
        self.root = root
        self.img_path = img_path
        self.label_path = label_path
        self.fold = fold
        # 通过csv的形式获取图像与对应的标签
        self.img, self.label = self.load_csv(str(self.fold)+'_train.csv')

    # 将所有的图像与对应的标签路径配对好写入csv
    def load_csv(self, filename):

        img, label = [], []
        # 读取csv文件
        with open(os.path.join(self.root, str(self.fold), filename)) as f:
            reader = csv.reader(f)
            for row in reader:
                m, n = row
                img.append(m)
                label.append(n)
        # 图像与标签的长度一样才正确
        assert len(img) == len(label)
        return img, label

    def __len__(self):
        # 返回数据集的大小
        return len(self.img)

    # 标签的one-hot编码函数，可使用其他方式编码
    def mask_to_onehot(self, mask, palette):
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


    def __getitem__(self, index):

        def str2img(x,y):
            r = np.random.rand()
            if 0 < r < 0.333:
                x = x
                y = y
            if 0.333 < r < 0.666:
                x = flip(x, 1)
                y = flip(y, 1)
            if 0.666 < r < 1:
               x = rotate(x, angle=90, axes=(0, 1))
               y = rotate(y, angle=90, axes=(0, 1))
            return x,y

        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意

                # 将标签使用PIL库导入进来并转换为矩阵-[H,W]
        img = np.array(Image.open(self.img[index]))
        label = np.array(Image.open(self.label[index]))
        img, label = str2img(img, label)

        # 将图像归一化至0-1
        img_max = img.max()
        img_min = img.min()
        img = (img - img_min) / (img_max - img_min)

        # 在最后一个轴上扩展一个维度-[H,W,1]
        img = np.expand_dims(img, axis=2)
        label = np.expand_dims(label, axis=2)

        # 使用one-hot进行编码-[H,W,num_class]
        # label = self.mask_to_onehot(mask=label, palette=[[0], [40], [80], [120], [160]])
        label = self.mask_to_onehot(mask=label, palette=[[0], [255]])

        # 转换维度将通道维度转换到第一个轴上-[num_class,H,W]
        img = img.transpose([2, 0, 1])
        label = label.transpose([2, 0, 1])

        # 返回值自动转换为torch的Tensor类型
        return img, label

# 创建验证数据加载的子类
class valuation_Dataset(Data.Dataset):
    def __init__(self, root, img_path, label_path, fold):
        super(valuation_Dataset, self).__init__()
        # 初始化
        self.root = root
        self.img_path = img_path
        self.label_path = label_path
        self.fold = fold
        # 通过csv的形式获取图像与对应的标签
        self.img, self.label = self.load_csv(str(self.fold) + '_val.csv')

    # 将所有的图像与对应的标签路径配对好写入csv
    def load_csv(self, filename):

        img, label = [], []
        # 读取csv文件
        with open(os.path.join(self.root, str(self.fold), filename)) as f:
            reader = csv.reader(f)
            for row in reader:
                m, n = row
                img.append(m)
                label.append(n)
        # 图像与标签的长度一样才正确
        assert len(img) == len(label)
        return img, label

    def __len__(self):
        # 返回数据集的大小
        return len(self.img)

    # 标签的one-hot编码函数，可使用其他方式编码(比如三个分类A,B,C。然后a：{1，0，0}；b：{0，1，0}；c：{0，0，1})
    def mask_to_onehot(self, mask, palette):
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

    def __getitem__(self, index):
        # 索引数据集中的某个数据，还可以对数据进行预处理
        # 下标index参数是必须有的，名字任意

        # 将标签使用PIL库导入进来并转换为矩阵-[H,W]
        img = np.array(Image.open(self.img[index]))
        label = np.array(Image.open(self.label[index]))

        # 将图像归一化至0-1
        img_max = img.max()
        img_min = img.min()
        img = (img - img_min) / (img_max - img_min)

        # 在最后一个轴上扩展一个维度-[H,W,1]
        img = np.expand_dims(img, axis=2)
        label = np.expand_dims(label, axis=2)

        # 使用one-hot进行编码-[H,W,num_class]
        # label = self.mask_to_onehot(mask=label, palette=[[0], [40], [80], [120], [160]])
        label = self.mask_to_onehot(mask=label, palette=[[0], [255]])

        # 转换维度将通道维度转换到第一个轴上-[num_class,H,W]
        img = img.transpose([2, 0, 1])
        label = label.transpose([2, 0, 1])

        # 返回值自动转换为torch的Tensor类型
        return img, label

def main():
    valuation_dataset = valuation_Dataset(args.csv_dir, args.val_dir, args.valuation_label_dir, fold)
    print(len(valuation_dataset))
    DL = Data.DataLoader(valuation_dataset, batch_size=2)
    # 调试训练
    for img, label in DL:
        print(img.shape, label.shape)

if __name__ == '__main__':
    main()
