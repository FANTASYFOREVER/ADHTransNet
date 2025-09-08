import os, csv
import numpy as np
import glob

root = r'/media/zhyl/Files/Fantasy/chuiti/6_png32/10_fold'
img_root = r'/media/zhyl/Files/Fantasy/chuiti/6_png32/10_fold/img'
label_root = r'/media/zhyl/Files/Fantasy/chuiti/6_png32/10_fold/label'

csv_path = os.path.join(root + '/' + 'csvs')
# os.mkdir(csv_path)

type_1_name = 'axz'
type_1_label = 'axz'

type_2_name = 'xzs'
type_2_label = 'xzs'

type_3_name = 'zcz'
type_3_label = 'zcz'

axz_list = []
axz_list_name = glob.glob(img_root + '/axz_T1*.png')
for i, filename in enumerate(axz_list_name):
    axz_one_name = filename.split('T1_')[1]
    axz_num = int(axz_one_name.split('_img')[0])
    axz_list.append(axz_num)
axz_list_num = list(set(axz_list))

xzs_list = []
xzs_list_name = glob.glob(img_root + '/xzs_T1*.png')
for i, filename in enumerate(xzs_list_name):
    xzs_one_name = filename.split('T1_')[1]
    xzs_num = int(xzs_one_name.split('_img')[0])
    xzs_list.append(xzs_num)
xzs_list_num = list(set(xzs_list))

zcz_list = []
zcz_list_name = glob.glob(img_root + '/zcz_T1*.png')
for i, filename in enumerate(zcz_list_name):
    zcz_one_name = filename.split('T1_')[1]
    zcz_num = int(zcz_one_name.split('_img')[0])
    zcz_list.append(zcz_num)
zcz_list_num = list(set(zcz_list))

# -----------------------------------------------------------------------
def search(A,B):
    root = A
    name = B
    search_name = glob.glob(root +'/'+ name)
    return search_name

def remove_num(All_num, delete_num1,delate_num2):
    z = []
    for m in All_num:
        if m not in delete_num1:
            if m not in delate_num2:
                z.append(m)
    return z

for i in range(10):
    axz_test_img_list = []
    axz_test_label_list = []
    axz_val_img_list = []
    axz_val_label_list = []
    axz_train_img_list = []
    axz_train_label_list = []

    xzs_test_img_list = []
    xzs_test_label_list = []
    xzs_val_img_list = []
    xzs_val_label_list = []
    xzs_train_img_list = []
    xzs_train_label_list = []

    zcz_test_img_list = []
    zcz_test_label_list = []
    zcz_val_img_list = []
    zcz_val_label_list = []
    zcz_train_img_list = []
    zcz_train_label_list = []

    #============================================================================
    # ============================================================================
    # ============================================================================
    #axz
    axz_test_num = axz_list_num[
                  int(0.1 * i * len(axz_list_num)):int(0.1 * (i+1) * len(axz_list_num))]
    if i < 9:
        axz_val_num = axz_list_num[
                      int(0.1 * (i+1) * len(axz_list_num)):int(0.1 * (i+2) * len(axz_list_num))]
    else:
        axz_val_num = axz_list_num[:int(0.1  * len(axz_list_num))]
    axz_train_num = remove_num(axz_list_num,axz_test_num,axz_val_num)

    #================================================================
    #================================================================
    # test
    for j, index in enumerate(axz_test_num):

        axz_T1_name = 'axz_T1_'+str(index)+'_'+'*.png'
        axz_T2_name = 'axz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg=search(img_root,axz_T1_name)
        for k, g in enumerate(listimg):
            axz_test_img_list.append(g)
        listimg = search(img_root, axz_T2_name)
        for k, g in enumerate(listimg):
            axz_test_img_list.append(g)
        # ==================label
        listlabel = search(label_root, axz_T1_name)
        for k, g in enumerate(listlabel):
            axz_test_label_list.append(g)
        listlabel = search(label_root, axz_T2_name)
        for k, g in enumerate(listlabel):
            axz_test_label_list.append(g)

    # ================================================================
    # ================================================================
    # val
    for j, index in enumerate(axz_val_num):

        axz_T1_name = 'axz_T1_'+str(index)+'_'+'*.png'
        axz_T2_name = 'axz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg=search(img_root,axz_T1_name)
        for k, g in enumerate(listimg):
            axz_val_img_list.append(g)
        listimg = search(img_root, axz_T2_name)
        for k, g in enumerate(listimg):
            axz_val_img_list.append(g)
        # ==================label
        listlabel = search(label_root, axz_T1_name)
        for k, g in enumerate(listlabel):
            axz_val_label_list.append(g)
        listlabel = search(label_root, axz_T2_name)
        for k, g in enumerate(listlabel):
            axz_val_label_list.append(g)

    # ================================================================
    # ================================================================
    # val

    for j, index in enumerate(axz_train_num):

        axz_T1_name = 'axz_T1_'+str(index)+'_'+'*.png'
        axz_T2_name = 'axz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg=search(img_root,axz_T1_name)
        for k, g in enumerate(listimg):
            axz_train_img_list.append(g)
        listimg = search(img_root, axz_T2_name)
        for k, g in enumerate(listimg):
            axz_train_img_list.append(g)
        # ==================label
        listlabel = search(label_root, axz_T1_name)
        for k, g in enumerate(listlabel):
            axz_train_label_list.append(g)
        listlabel = search(label_root, axz_T2_name)
        for k, g in enumerate(listlabel):
            axz_train_label_list.append(g)

    # ============================================================================
    # ============================================================================
    # ============================================================================
    # xzs
    xzs_test_num = xzs_list_num[
                   int(0.1 * i * len(xzs_list_num)):int(0.1 * (i + 1) * len(xzs_list_num))]
    if i < 9:
        xzs_val_num = xzs_list_num[
                      int(0.1 * (i + 1) * len(xzs_list_num)):int(0.1 * (i + 2) * len(xzs_list_num))]
    else:
        xzs_val_num = xzs_list_num[:int(0.1 * len(xzs_list_num))]
    xzs_train_num = remove_num(xzs_list_num, xzs_test_num, xzs_val_num)

    # ================================================================
    # ================================================================
    # test
    for j, index in enumerate(xzs_test_num):

        xzs_T1_name = 'xzs_T1_' + str(index) + '_' + '*.png'
        xzs_T2_name = 'xzs_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, xzs_T1_name)
        for k, g in enumerate(listimg):
            xzs_test_img_list.append(g)
        listimg = search(img_root, xzs_T2_name)
        for k, g in enumerate(listimg):
            xzs_test_img_list.append(g)
        # ==================label
        listlabel = search(label_root, xzs_T1_name)
        for k, g in enumerate(listlabel):
            xzs_test_label_list.append(g)
        listlabel = search(label_root, xzs_T2_name)
        for k, g in enumerate(listlabel):
            xzs_test_label_list.append(g)

    # ================================================================
    # ================================================================
    # val
    for j, index in enumerate(xzs_val_num):

        xzs_T1_name = 'xzs_T1_' + str(index) + '_' + '*.png'
        xzs_T2_name = 'xzs_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, xzs_T1_name)
        for k, g in enumerate(listimg):
            xzs_val_img_list.append(g)
        listimg = search(img_root, xzs_T2_name)
        for k, g in enumerate(listimg):
            xzs_val_img_list.append(g)
        # ==================label
        listlabel = search(label_root, xzs_T1_name)
        for k, g in enumerate(listlabel):
            xzs_val_label_list.append(g)
        listlabel = search(label_root, xzs_T2_name)
        for k, g in enumerate(listlabel):
            xzs_val_label_list.append(g)

    # ================================================================
    # ================================================================
    # train

    for j, index in enumerate(xzs_train_num):

        xzs_T1_name = 'xzs_T1_' + str(index) + '_' + '*.png'
        xzs_T2_name = 'xzs_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, xzs_T1_name)
        for k, g in enumerate(listimg):
            xzs_train_img_list.append(g)
        listimg = search(img_root, xzs_T2_name)
        for k, g in enumerate(listimg):
            xzs_train_img_list.append(g)
        # ==================label
        listlabel = search(label_root, xzs_T1_name)
        for k, g in enumerate(listlabel):
            xzs_train_label_list.append(g)
        listlabel = search(label_root, xzs_T2_name)
        for k, g in enumerate(listlabel):
            xzs_train_label_list.append(g)

    # ============================================================================
    # ============================================================================
    # ============================================================================
    # xzs
    zcz_test_num = zcz_list_num[
                   int(0.1 * i * len(zcz_list_num)):int(0.1 * (i + 1) * len(zcz_list_num))]
    if i < 9:
        zcz_val_num = zcz_list_num[
                      int(0.1 * (i + 1) * len(zcz_list_num)):int(0.1 * (i + 2) * len(zcz_list_num))]
    else:
        zcz_val_num = zcz_list_num[:int(0.1 * len(zcz_list_num))]
    zcz_train_num = remove_num(zcz_list_num, zcz_test_num, zcz_val_num)

    # ================================================================
    # ================================================================
    # test
    for j, index in enumerate(zcz_test_num):

        zcz_T1_name = 'zcz_T1_' + str(index) + '_' + '*.png'
        zcz_T2_name = 'zcz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, zcz_T1_name)
        for k, g in enumerate(listimg):
            zcz_test_img_list.append(g)
        listimg = search(img_root, zcz_T2_name)
        for k, g in enumerate(listimg):
            zcz_test_img_list.append(g)
        # ==================label
        listlabel = search(label_root, zcz_T1_name)
        for k, g in enumerate(listlabel):
            zcz_test_label_list.append(g)
        listlabel = search(label_root, zcz_T2_name)
        for k, g in enumerate(listlabel):
            zcz_test_label_list.append(g)

    # ================================================================
    # ================================================================
    # val
    for j, index in enumerate(zcz_val_num):

        zcz_T1_name = 'zcz_T1_' + str(index) + '_' + '*.png'
        zcz_T2_name = 'zcz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, zcz_T1_name)
        for k, g in enumerate(listimg):
            zcz_val_img_list.append(g)
        listimg = search(img_root, zcz_T2_name)
        for k, g in enumerate(listimg):
            zcz_val_img_list.append(g)
        # ==================label
        listlabel = search(label_root, zcz_T1_name)
        for k, g in enumerate(listlabel):
            zcz_val_label_list.append(g)
        listlabel = search(label_root, zcz_T2_name)
        for k, g in enumerate(listlabel):
            zcz_val_label_list.append(g)

    # ================================================================
    # ================================================================
    # train

    for j, index in enumerate(zcz_train_num):

        zcz_T1_name = 'zcz_T1_' + str(index) + '_' + '*.png'
        zcz_T2_name = 'zcz_T2_' + str(index) + '_' + '*.png'
        # =================img
        listimg = search(img_root, zcz_T1_name)
        for k, g in enumerate(listimg):
            zcz_train_img_list.append(g)
        listimg = search(img_root, zcz_T2_name)
        for k, g in enumerate(listimg):
            zcz_train_img_list.append(g)
        # ==================label
        listlabel = search(label_root, zcz_T1_name)
        for k, g in enumerate(listlabel):
            zcz_train_label_list.append(g)
        listlabel = search(label_root, zcz_T2_name)
        for k, g in enumerate(listlabel):
            zcz_train_label_list.append(g)
# ----------------------------------------------------------------------------

    train_img = np.concatenate((axz_train_img_list, xzs_train_img_list, zcz_train_img_list),axis=0)
    np.random.shuffle(train_img)
    train_img = train_img.tolist()
    train_label = np.concatenate((axz_train_label_list, xzs_train_label_list, zcz_train_label_list), axis=0)
    train_label = train_label.tolist()

    val_img = np.concatenate((axz_val_img_list, xzs_val_img_list, zcz_val_img_list),axis=0)
    np.random.shuffle(val_img)
    val_img = val_img.tolist()
    val_label = np.concatenate((axz_val_label_list, xzs_val_label_list, zcz_val_label_list), axis=0)
    val_label = val_label.tolist()

    test_img = np.concatenate((axz_test_img_list, xzs_test_img_list, zcz_test_img_list),axis=0)
    test_img = test_img.tolist()
    test_label = np.concatenate((axz_test_label_list, xzs_test_label_list, zcz_test_label_list), axis=0)
    test_label = test_label.tolist()
# ----------------------------------------------------------------------------
    # train, write into csv
    csv_path_for_one_fold = os.path.join(csv_path + '/' + str(i + 1))
    csv_name_train = str(i + 1) + '_train.csv'
    train_num = len(train_img)
    print(train_num)

    with open(os.path.join(csv_path_for_one_fold, csv_name_train), mode='w', newline='') as f:
        writer = csv.writer(f)
        #
        for img in train_img:
            for label in train_label:
                # 将图像和label的主路径剥离只剩下图像和label的名称
                img_name = os.path.split(img)[1]
                label_name = os.path.split(label)[1]
                # 将图像和label的编号提取出来
                label_name_qian = label_name.split('_label_')[0]
                label_name_hou = label_name.split('_label_')[1]
                # img_name_num1 = img_name[-5:-4]

                img_name_qian = img_name.split('_img_')[0]
                img_name_hou = img_name.split('_img_')[1]

                # 如果图像和label的编号对应起来则找到图像对应的标签并写入csv文件
                if img_name_qian == label_name_qian and img_name_hou == label_name_hou:
                    writer.writerow([img, label])


    # val, write into csv
    csv_name_val = str(i + 1) + '_val.csv'
    val_num = len(val_img)
    print(val_num)

    with open(os.path.join(csv_path_for_one_fold, csv_name_val), mode='w', newline='') as f:
        writer = csv.writer(f)
        #
        for img in val_img:
            for label in val_label:
                # 将图像和label的主路径剥离只剩下图像和label的名称
                img_name = os.path.split(img)[1]
                label_name = os.path.split(label)[1]
                # 将图像和label的编号提取出来
                label_name_qian = label_name.split('_label_')[0]
                label_name_hou = label_name.split('_label_')[1]
                # img_name_num1 = img_name[-5:-4]

                img_name_qian = img_name.split('_img_')[0]
                img_name_hou = img_name.split('_img_')[1]

                # 如果图像和label的编号对应起来则找到图像对应的标签并写入csv文件
                if img_name_qian == label_name_qian and img_name_hou == label_name_hou:
                    writer.writerow([img, label])

    # test, write into csv

    csv_name_test = str(i + 1) + '_test.csv'
    test_num = len(test_img)
    print(test_num)

    with open(os.path.join(csv_path_for_one_fold, csv_name_test), mode='w', newline='') as f:
        writer = csv.writer(f)
        #
        for img in test_img:
            for label in test_label:
                # 将图像和label的主路径剥离只剩下图像和label的名称
                img_name = os.path.split(img)[1]
                label_name = os.path.split(label)[1]
                # 将图像和label的编号提取出来
                label_name_qian = label_name.split('_label_')[0]
                label_name_hou = label_name.split('_label_')[1]
                # img_name_num1 = img_name[-5:-4]

                img_name_qian = img_name.split('_img_')[0]
                img_name_hou = img_name.split('_img_')[1]

                # 如果图像和label的编号对应起来则找到图像对应的标签并写入csv文件
                if img_name_qian == label_name_qian and img_name_hou == label_name_hou:
                    writer.writerow([img, label])

    print(i+1, 'fold over')

print('\nOver file generation for 10 fold cross validation, pls check it out.')


