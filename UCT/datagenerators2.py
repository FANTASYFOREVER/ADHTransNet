# 导入加载数据使用到的库
import os
import glob
import random, csv
import numpy as np
from PIL import Image
import torch.utils.data as Data
# 调试数据加载时的参数加载
from config import args

'''
通过继承Data.Dataset，实现将一组Tensor数据对封装成Tensor数据集
至少要重载__init__，__len__和__getitem__方法
'''

# 创建训练数据加载的子类
class train_Dataset(Data.Dataset):
    def __init__(self, root, img_path, label_path):
        super(train_Dataset, self).__init__()
        # 初始化
        self.root = root
        self.img_path = img_path
        self.label_path = label_path
        # 通过csv的形式获取图像与对应的标签
        self.img, self.label = self.load_csv('train.csv')

    # 将所有的图像与对应的标签路径配对好写入csv
    def load_csv(self, filename):
        # 判断本路径下是否有train.csv文件，没有的话就创建一个csv文件并将配对好的数据的路径写进去
        if not os.path.exists(os.path.join(self.root, filename)):
            # 遍历图像路径下的所有数据，并将所有图像数据的路径循环写入到images_lst列表中
            images_lst = []
            for img_name in sorted(os.listdir(os.path.join(self.img_path))):
                images_lst += glob.glob(os.path.join(self.img_path, img_name))

            # 遍历标签路径下所有数据对应的标签，并将所有标签的路径循环写入到label_lst列表中
            label_lst = []
            for label_name in sorted(os.listdir(os.path.join(self.label_path))):
                label_lst += glob.glob(os.path.join(self.label_path, label_name))

            # 将images_lst和label_lst列表打乱
            random.shuffle(images_lst)
            random.shuffle(label_lst)

            # 创建csv文件准备将图像数据和图像数据所对应的label路径写入csv中
            with open(os.path.join(self.root, filename), mode='w', newline='') as f:
                writer = csv.writer(f)
                for img in images_lst:
                    for label in label_lst:
                        # 将图像和label的主路径剥离只剩下图像和label的名称
                        img_name = os.path.split(img)[1]
                        label_name = os.path.split(label)[1]
                        # 将图像和label的编号提取出来
                        img_name_num = img_name.split('_')[0]
                        label_name_num = label_name.split('_')[0]
                        # 如果图像和label的编号对应起来则找到图像对应的标签并写入csv文件
                        if img_name_num == label_name_num:
                            writer.writerow([img, label])
        # 创建img，label两个列表，在csv中按行读取的图像及标签对应的路径写入到这两个列表中
        img, label = [], []
        # 读取csv文件
        with open(os.path.join(self.root, filename)) as f:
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
        label = self.mask_to_onehot(mask=label, palette=[[0], [40], [80], [120], [160]])

        # 转换维度将通道维度转换到第一个轴上-[num_class,H,W]
        img = img.transpose([2, 0, 1])
        label = label.transpose([2, 0, 1])

        # 返回值自动转换为torch的Tensor类型
        return img, label

# 创建验证数据加载的子类
class valuation_Dataset(Data.Dataset):
    def __init__(self, root, img_path, label_path):
        super(valuation_Dataset, self).__init__()
        # 初始化
        self.root = root
        self.img_path = img_path
        self.label_path = label_path
        # 通过csv的形式获取图像与对应的标签
        self.img, self.label = self.load_csv('valuation.csv')

    # 将所有的图像与对应的标签路径配对好写入csv
    def load_csv(self, filename):
        # 判断本路径下是否有train.csv文件，没有的话就创建一个csv文件并将配对好的数据的路径写进去
        if not os.path.exists(os.path.join(self.root, filename)):
            # 遍历图像路径下的所有数据，并将所有图像数据的路径循环写入到images_lst列表中
            images_lst = []
            for img_name in sorted(os.listdir(os.path.join(self.img_path))):
                images_lst += glob.glob(os.path.join(self.img_path, img_name))

            # 遍历标签路径下所有数据对应的标签，并将所有标签的路径循环写入到label_lst列表中
            label_lst = []
            for label_name in sorted(os.listdir(os.path.join(self.label_path))):
                label_lst += glob.glob(os.path.join(self.label_path, label_name))

            # 将images_lst和label_lst列表打乱
            random.shuffle(images_lst)
            random.shuffle(label_lst)

            # 创建csv文件准备将图像数据和图像数据所对应的label路径写入csv中
            with open(os.path.join(self.root, filename), mode='w', newline='') as f:
                writer = csv.writer(f)
                for img in images_lst:
                    for label in label_lst:
                        # 将图像和label的主路径剥离只剩下图像和label的名称
                        img_name = os.path.split(img)[1]
                        label_name = os.path.split(label)[1]
                        # 将图像和label的编号提取出来
                        img_name_num = img_name.split('_')[0]
                        label_name_num = label_name.split('_')[0]
                        # 如果图像和label的编号对应起来则找到图像对应的标签并写入csv文件
                        if img_name_num == label_name_num:
                            writer.writerow([img, label])
        # 创建img，label两个列表，在csv中按行读取的图像及标签对应的路径写入到这两个列表中
        img, label = [], []
        # 读取csv文件
        with open(os.path.join(self.root, filename)) as f:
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
        label = self.mask_to_onehot(mask=label, palette=[[0], [40], [80], [120], [160]])

        # 转换维度将通道维度转换到第一个轴上-[num_class,H,W]
        img = img.transpose([2, 0, 1])
        label = label.transpose([2, 0, 1])

        # 返回值自动转换为torch的Tensor类型
        return img, label

def main():
    train_dataset = train_Dataset(args.csv_dir, args.train_img_dir, args.train_label_dir)
    print(len(train_dataset))
    DL = Data.DataLoader(train_dataset, batch_size=2)
    # 调试训练
    for fixed_img, moving_img in DL:
        print(fixed_img.shape, moving_img.shape)
    # 调试验证
    # for fixed_img, moving_img, fixed_label, moving_label in DL:
    #     print(fixed_img.shape, moving_img.shape, fixed_label.shape, moving_label.shape)

if __name__ == '__main__':
    main()
