#!python3
import argparse
import os
import torch
import cv2
import numpy as np
from experiment import Structure, Experiment
from concern.config import Configurable, Config
import math
import torch.nn.functional as F
"""
experiments/seg_detector/totaltext_resnet18_deform_thre.yaml\
--resume
outputs/workspace/DB-mulcls/model_epoch_984_minibatch_52200
--box_thresh
0.01
--visualize
--image_path
./datasets/my_test_datasets




"""

def main():
    parser = argparse.ArgumentParser(description='Text Recognition Training')
    parser.add_argument('exp', type=str)
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--image_path', type=str, help='image path')
    parser.add_argument('--result_dir', type=str, default='./demo_results_new/', help='path to save results')
    parser.add_argument('--data', type=str,
                        help='The name of dataloader which will be evaluated on.')
    parser.add_argument('--image_short_side', type=int, default=736,
                        help='The threshold to replace it in the representers')
    parser.add_argument('--thresh', type=float,
                        help='The threshold to replace it in the representers')
    parser.add_argument('--box_thresh', type=float, default=0.6,
                        help='The threshold to replace it in the representers')
    parser.add_argument('--visualize', action='store_true',
                        help='visualize maps in tensorboard')
    parser.add_argument('--resize', action='store_true',
                        help='resize')
    parser.add_argument('--polygon', action='store_true',
                        help='output polygons if true')
    parser.add_argument('--eager', '--eager_show', action='store_true', dest='eager_show',
                        help='Show iamges eagerly')

    args = parser.parse_args()
    args = vars(args)
    args = {k: v for k, v in args.items() if v is not None}

    conf = Config()
    experiment_args = conf.compile(conf.load(args['exp']))['Experiment']
    experiment_args.update(cmd=args)
    experiment = Configurable.construct_class_from_config(experiment_args)  # 出现问题

    Demo(experiment, experiment_args, cmd=args).inference(args['image_path'], args['visualize'])


class Demo:
    def __init__(self, experiment, args, cmd=dict()):
        # self.RGB_MEAN = np.array([122.67891434, 116.66876762, 104.00698793])
        self.RGB_MEAN = np.array([122.67891434, 116.66876762, 104.00698793])
        self.experiment = experiment
        print('11111111111111111111111111111111111111111111111111')
        # print('args:',args)
        experiment.load('evaluation', **args)
        print('33333333333333333333333333333333333333333333333')
        self.args = cmd
        model_saver = experiment.train.model_saver
        self.structure = experiment.structure
        self.model_path = self.args['resume']
        print('22222222222222222222222222222222222222222222222222')

    def init_torch_tensor(self):
        # Use gpu or not
        torch.set_default_tensor_type('torch.FloatTensor')
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            self.device = torch.device('cpu')

    def init_model(self):
        model = self.structure.builder.build(self.device)
        return model

    def resume(self, model, path):
        if not os.path.exists(path):
            print("Checkpoint not found: " + path)
            return
        print("Resuming from " + path)
        states = torch.load(
            path, map_location=self.device)
        model.load_state_dict(states, strict=False)
        print("Resumed from " + path)

    def resize_image(self, img):
        height, width, _ = img.shape
        if height < width:
            new_height = self.args['image_short_side']
            new_width = int(math.ceil(new_height / height * width / 32) * 32)
        else:
            new_width = self.args['image_short_side']
            new_height = int(math.ceil(new_width / width * height / 32) * 32)
        resized_img = cv2.resize(img, (new_width, new_height))
        return resized_img

    def load_image(self, image_path):
        print('=====================image_path:', image_path)
        ###########################################################################
        img = cv2.imread(image_path, cv2.IMREAD_COLOR).astype('float32')
        # gif = cv2.VideoCapture(image_path)
        # ret, img = gif.read()
        # img = img.astype('float32')
        # img=img[:,:,:-1]
        ##########################################################################################
        original_shape = img.shape[:2]
        img = self.resize_image(img)
        img -= self.RGB_MEAN
        img /= 255.
        img = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)
        return img, original_shape

    def format_output(self, batch, output):
        batch_boxes, batch_scores = output
        for index in range(batch['image'].size(0)):
            original_shape = batch['shape'][index]
            filename = batch['filename'][index]
            result_file_name = 'res_' + filename.split('/')[-1].split('.')[0] + '.txt'
            result_file_path = os.path.join(self.args['result_dir'], result_file_name)
            boxes = batch_boxes[index]
            scores = batch_scores[index]
            if self.args['polygon']:
                with open(result_file_path, 'wt') as res:
                    for i, box in enumerate(boxes):
                        box = np.array(box).reshape(-1).tolist()
                        result = ",".join([str(int(x)) for x in box])
                        score = scores[i]
                        res.write(result + ',' + str(score) + "\n")
            else:
                with open(result_file_path, 'wt') as res:
                    for i in range(boxes.shape[0]):
                        score = scores[i]
                        if score < self.args['box_thresh']:
                            continue
                        box = boxes[i, :, :].reshape(-1).tolist()
                        result = ",".join([str(int(x)) for x in box])
                        res.write(result + ',' + str(score) + "\n")

    def inference(self, image_path, visualize=False):
        self.init_torch_tensor()
        model = self.init_model()
        self.resume(model, self.model_path)
        all_matircs = {}
        model.eval()
        batch = dict()
        batch['filename'] = [image_path]  # 当做是一个包含很多图片的文件夹
        print('=============================batch[filename]:', batch['filename'])
        with torch.no_grad():
           for i in os.listdir(batch['filename'][0]):
                detail_imge_path = os.path.join(batch['filename'][0], i)
                ########################################
                original_img = cv2.imread(detail_imge_path)
                # gif = cv2.VideoCapture(detail_imge_path)
                # ret, original_img = gif.read()
                # # original_img = original_img[:, :, :-1]
                #############################################################
                # re_img = self.resize_image(original_img)
                img, original_shape = self.load_image(detail_imge_path)
                batch['shape'] = [original_shape]

                batch['image'] = img
                # pred = model.forward(batch, training=False)
                ###########################################
                pred, mcls =  model.forward(batch, training=False)
                print('pred:',pred.shape)

                b, _, w, h = mcls.shape
                n_class = 11
                out_class = mcls.permute(0, 2, 3, 1).reshape(-1, n_class)
                out_class = F.softmax(out_class, -1)
                out_class = out_class.max(1)[1].reshape(b, w, h).unsqueeze(1)
                Test_Flag = True
                if Test_Flag:  # 改造的代码
                    boxes_batch, scores_batch, classes_batch = self.structure.representer.represent(batch, pred, out_class.numpy(), is_output_polygon=self.args['polygon'])

                    ## 可以使用的代码-按照原先工程的思路该造的
                    # vis_image = self.structure.visualizer.demo_visualize_with_class(detail_imge_path, boxes_batch, classes_batch)
                    # cv2.imwrite(os.path.join(self.args['result_dir'], i), vis_image)
                    print('=====begin======')
                    print('boxes_batch:',boxes_batch)
                    print('=====end======')
                    for index in range(len(boxes_batch[0])):
                        print(boxes_batch[0][index])
                        print(original_img.shape)
                        box_info = boxes_batch[0][index]
                        x0, y0 = int(box_info[0][0]), int(box_info[0][1])  #
                        x1, y1 = int(box_info[1][0]), int(box_info[1][1])
                        x2, y2 = int(box_info[2][0]), int(box_info[2][1])
                        x3, y3 = int(box_info[3][0]), int(box_info[3][1])

                        cv2.line(original_img, (x0, y0), (x1, y1), color=(0, 255, 0), thickness=1)
                        cv2.line(original_img, (x2, y2), (x1, y1), color=(0, 255, 0), thickness=1)
                        cv2.line(original_img, (x2, y2), (x3, y3), color=(0, 255, 0), thickness=1)
                        cv2.line(original_img, (x0, y0), (x3, y3), color=(0, 255, 0), thickness=1)
                        ########### 求出中心点
                        center_x, center_y = abs(x2 + x0)//2, abs(y2 + y0)//2
                        ######################
                        cv2.putText(original_img, str(int(classes_batch[0][index])), (int(center_x), int(center_y)), cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 1)
                        # cv2.putText(original_img, str(int(classes_batch[0][index])), (int(x1), int(y1)), cv2.FONT_HERSHEY_COMPLEX, 1.0, (100, 200, 200), 1)

                    ####################################################################################################
                    cv2.imwrite(os.path.join(self.args['result_dir'], i), original_img) # raw
                    # print('original_img-shape:',original_img.shape)
                    # cv2.imwrite(os.path.join(self.args['result_dir'], i.repalce('.gif','.png')), original_img)




                    ############################################################################################################
                        # cv2.imshow(' ',original_img)
                        # cv2.waitKey()


                else:
                    ############################################
                    output = self.structure.representer.represent(batch, pred, is_output_polygon=self.args['polygon'])
                    print('='*10)
                    print(output)
                    print('-'*10)
                    if not os.path.isdir(self.args['result_dir']):
                         os.mkdir(self.args['result_dir'])
                    self.format_output(batch, output)


                    vis_image = self.structure.visualizer.demo_visualize(detail_imge_path, output)
                    # cv2.imwrite(os.path.join(self.args['result_dir'], detail_imge_path.split('/')[-1].split('.')[0] + '.jpg'), vis_image)
                    cv2.imwrite(os.path.join(self.args['result_dir'], i), vis_image)


if __name__ == '__main__':
    main()
