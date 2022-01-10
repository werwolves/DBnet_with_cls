# -*- coding: utf-8 -*-
# @Time    : 2021/11/5 17:09
# @Authon  : Alex
# @File    : main.py
# @Software: PyCharm
# @Describe: 
import os
import shutil

import numpy as np
import cv2


src_img_path = r'./train_images'
src_label_path = r'./train_gts'

dst_img_path = r'./test_images'
dst_label_path = r'./test_gts'

gen_img_list_file = r'./train_list.txt'

with open(gen_img_list_file,'w',encoding='utf-8') as writer:
    for i in os.listdir(src_img_path):
        want_w_content = i + '\n'
        writer.write(want_w_content)
        detail_src_path = os.path.join(src_img_path,i)
        detail_dst_path = os.path.join(dst_img_path,i)
        shutil.copy(detail_src_path, detail_dst_path)
shutil.copy(gen_img_list_file,'./test_list.txt')

for i in os.listdir(src_label_path):
    detail_src_path = os.path.join(src_label_path,i)
    detail_dst_path = os.path.join(dst_label_path,i)
    shutil.copy(detail_src_path, detail_dst_path)




