文本定位+多分类修改的区域
1. data/image_dataset.py                      的 load_ann() 把标签给读取下来
2. data/processes/make_seg_detection_data.py  的 process()  主要是 构建 分类的标签
3. decoders/seg_detector.py                   的 class SegDetector ->forward() 增加一个 预测 标签的分支
4. decoders/mulclass.py                       的 class MulClassLoss  为分类写一个损失函数
5. decoders/seg_detector_loss.py              的 class L1BalanceCELosswithMulCls ->forward() 把4中的损失加了进去


不太方便的地方，还未来的及修改的
在工程中搜索 class-hou  修改本次 任务中的 类别总数     (eg: 类别总数->5    在数据的标签类别可能出现的值为-> 0、1、2、3、4)