# -*- coding: utf-8 -*-
# @Time    : 2021/11/22 16:23
# @Authon  : Alex
# @File    : mulclass.py
# @Software: PyCharm
# @Describe:
import torch
import torch.nn as nn
import torch.nn.functional as F

class MulClassLoss(nn.Module):
    def __init__(self, ):
        super(MulClassLoss, self).__init__()

    def one_hot(self, x, class_count):
        # 第一构造一个[class_count, class_count]的对角线为1的向量
        # 第二保留label对应的行并返回
        return torch.eye(class_count)[x, :]
    # pre_score.shape = [2,n_class,640,640]   gt_score.shape = [2,1,640,640]
    def forward(self, pre_score, gt_score, n_class):
        gt_score = gt_score.reshape(-1)
        index = gt_score > 0
        if index.sum() > 0:
            pre_score = pre_score.permute(0, 2, 3, 1).reshape(-1, n_class)
            # pre_score = pre_score.permute(0, 2, 3, 1).reshape(-1)
            gt_score = gt_score[index]
            # gt_score = gt_score - 1
            gt_score = gt_score - 1
            # print('gt_score:',gt_score)
            pre_score = pre_score[index]
            class_loss = F.cross_entropy(pre_score, gt_score.long(), ignore_index=-1)
            # print('================class_loss:%s================'%(class_loss))
        else:
            class_loss = torch.tensor(0.0).cuda()
        return class_loss


