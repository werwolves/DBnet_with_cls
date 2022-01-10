import os
import shutil
from tqdm import tqdm

# txt_path = r'E:\find_piano\real_piano_first\gangqinpu_zone_label'
# xml_path = r'E:\find_piano\real_piano_first\gangqinpu_zone_label2xml'
txt_path = r'./img_test'
xml_path = r'./img_test'
# if not os.path.exists(xml_path):
#     os.mkdir(xml_path)

for i in tqdm(os.listdir(txt_path)):
    if i.endswith('.txt'):
        tail_path = txt_path + '/' + i
        with open(tail_path,'r') as fr:
            content = fr.readlines()
            result = xml_path + '/' + os.path.basename(i).replace('.txt','.xml')
            with open(result, 'w') as fw:
                fw.write('<annotation>\n')
                fw.write('\t<folder>h</folder>\n')
                fw.write('\t<filename>s</filename>\n')
                fw.write('\t<path>c</path>\n')
                for con in content:
                    fw.write('\t<object>\n')
                    fw.write('\t\t<name>%s</name>\n'%(con.split(',')[-1].strip()))
                    fw.write('\t\t<bndbox>\n')
                    fw.write('\t\t\t<xmin>%s</xmin>\n'%(  int(float(con.split(',')[0])) ) )
                    fw.write('\t\t\t<ymin>%s</ymin>\n'%(  int(float(con.split(',')[1])) ) )
                    fw.write('\t\t\t<xmax>%s</xmax>\n'%(  int(float(con.split(',')[2])) ) )
                    fw.write('\t\t\t<ymax>%s</ymax>\n'%(  int(float(con.split(',')[3].strip()      )) ) )
                    fw.write('\t\t</bndbox>\n')
                    fw.write('\t</object>\n')
                fw.write('</annotation>')
            print('over.......')

