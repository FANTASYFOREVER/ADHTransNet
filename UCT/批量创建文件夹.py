import os
import shutil
import sys
import numpy as np
import nibabel as nib
import pandas as pd
import SimpleITK as sitk
import matplotlib.pyplot as plt
import pydicom
import tqdm


#批量创建文件夹
# path='C:\\Users\\song\\Desktop\\data'
# for x in range(1,107):
#     filename=str(x)
#     dirname=path+'\\'+filename
#     if filename not in os.listdir(path):
#         os.mkdir(dirname)
#批量移动图像
# path1 = "C:\\Users\\song\\Desktop\\data\\脑出血data\\data"
# path2 = "C:\\Users\\song\\Desktop\data"
# path4 = "_img.nii.gz"
# for i in range(1,70):
#     file = str(i)
#     dirname1= path1+'\\'+file+path4
#     dirname2 = path2 + '\\'+file
#
#     shutil.move(dirname1,dirname2)

#批量移动标签
# path1 = "C:\\Users\\song\\Desktop\\data\\脑出血data\\data"
# path2 = "C:\\Users\\song\\Desktop\data"
# path4 = "_label.nii.gz"
# for i in range(1,70):
#     file = str(i)
#     dirname1= path1+'\\'+file+path4
#     dirname2 = path2 + '\\'+file
#
#     shutil.move(dirname1,dirname2)
#批量给图像改名
# for i in range(1,70):
#     path1 = 'C:\\Users\\song\\Desktop\\data'
#     newname =path1 + '\\'+str(i) +'\\'+ 'img.nii.gz'
#     oldname = path1+'\\' +str(i) +'\\'+str(i)+'_img.nii.gz'
#     os.rename(oldname,newname)
#批量给标签改名
# for i in range(1,70):
#     path1 = 'C:\\Users\\song\\Desktop\\data'
#     path2 = "_lab.png"
#     newname =path1 + '\\'+str(i) +'\\'+ 'mask.nii.gz'
#     oldname = path1+'\\' +str(i) +'\\'+str(i)+'_label.nii.gz'
#     os.rename(oldname,newname)


# path1 = "C:\\Users\\song\\Desktop\\data\\BaoJiaXin-0106835"
# path2 = "C:\\Users\\song\\Desktop\data\\labels"
# for i in range(2,106):
#     oldfile= path1+'\\0'+str(i)+'\\'+str(i)+'_lab.png'
#     nwefile = path2
#     shutil.move(oldfile,nwefile)#(old,new)



