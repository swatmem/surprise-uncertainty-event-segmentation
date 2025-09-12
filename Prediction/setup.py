import os, sys
import argparse

sys.path.append('.')
from Prediction.gpuenv import env_dev

# rsync server/init.py yyao01@cottontail2.wesleyan.edu:/zfshomes/yyao01/ezzlab/GPT2/Prediction/init.py

parser = argparse.ArgumentParser(
    prog='Text Probability Analysis',
    description='Analyze the probability of each word in the text based on previous text',
    epilog=''
)
parser.add_argument('--sym', default='',help="default is '!', '?', '.', ',', ' ', '(', ')', add more symbols to the dataset")
parser.add_argument('--trmax',default=1000,type=int,help='The length of each iter')
parser.add_argument('-sb',default=1,type=int,help='Symbol or no symbol')

parser.add_argument('-tp',default='/zfshomes/yyao01/ezzlab/GPT2/Prediction/text.txt',help='file_path')
parser.add_argument('-mn',default=10,help='model index')
parser.add_argument('-v',default='gpt2',help='version_of_gpt2')
parser.add_argument('--trained',default=0,type=int,help='If use trained model, input 1 or 0')
parser.add_argument('-sp',default='/zfshomes/yyao01/ezzlab/GPT2/Prediction/result.csv',help='save path')

parser.add_argument('--device',default=env_dev())
parser.add_argument('--type',default='gpt2',help='pretrained model type')
parser.add_argument('--ds_size',default=512, type=int,help='the size of each divided sample')
parser.add_argument('-lr',default=2e-5,type=float,help='learning rate')
parser.add_argument('-ep',default=10,type=int,help='epoch')
parser.add_argument('-bt',default=4,type=int,help='batch size')
parser.add_argument('-wu',default=100,type=int,help='warm up steps')
parser.add_argument('-ds',default='/zfshomes/yyao01/ezzlab/GPT2/Prediction/dataset/dataset.txt',help='dataset')

args = parser.parse_args()