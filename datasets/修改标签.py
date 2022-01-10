# -*- coding: utf-8 -*-
# @Time    : 2021/11/22 17:21
# @Authon  : Alex
# @File    : 修改标签.py
# @Software: PyCharm
# @Describe: 
import os
import shutil
from tqdm import tqdm
import numpy as np
import cv2
import random

n_class = [1,2,3,4,5,6,7,8,9,10]
path = r'./train_gts'
for i in os.listdir(path):
    detail_path = os.path.join(path, i)
    contents = []
    with open(detail_path,'r',encoding='utf-8') as reader:
        contents = reader.readlines()
    with open(detail_path, 'w', encoding='utf-8') as writer:
        for content in contents:
            content = content.strip()
            con_list = content.split(',')
            con_list[-1] = n_class[random.randint(0,len(n_class)-1)]
            new_con = con_list[0] + ',' + con_list[1] + ',' + con_list[2] + ',' + con_list[3] + ',' +\
                    con_list[4] + ',' + con_list[5] + ',' + con_list[6] + ',' + con_list[7] + ',' + str(con_list[8]) + '\n'
            writer.write(new_con)