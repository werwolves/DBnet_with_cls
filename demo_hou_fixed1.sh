CUDA_VISIBLE_DEVICES=2 
python demo_hou_fixed.py experiments/seg_detector/totaltext_resnet18_deform_thre.yaml\
--image_path datasets/test_images 
--resume outputs/workspace/DB/SegDetectorModel-seg_detector/resnet18/L1BalanceCELoss/model/model_epoch_642_minibatch_18000
--box_thresh 0.01  
--visualize  
--image_path /usr/hsc_projects/DB-master/datasets/my_test_datasets                 