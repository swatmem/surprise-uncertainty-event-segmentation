# preprocess training datasets
import os, sys

sys.path.append('.')
from Prediction.setup import args

# rsync server/preprocess.py yyao01@cottontail2.wesleyan.edu:/zfshomes/yyao01/ezzlab/GPT2/Prediction/preprocess.py

if args.sb == 1:
    sym = {'!', '?', '.', ',', ' ', '(', ')'}
    sym.add(args.sym)
elif args.sb == 2:
    sym = {'!', '?', '.', ',', ' ', '(', ')',"’","'",'"'}
else:
    sym = {}

def preprocess(path : str):
    dire, name = os.path.split(path)
    output = open(os.path.join(dire,'preprocessed',f'{name[:-4]}-preprocessed.txt'),'w')
    count = 0
    it = 1
    with open(path,'r',encoding='utf-8') as ds:
        for line in iter(ds.readline, ''):
            for i in line:
                if i == "’":
                    output.write("'")
                elif (i >= 'A' and i <= 'z') or (i >= '0' and i <= '9') or (i == ' ') or (i in sym):
                    output.write(i)
                    count += 1
            if count >= args.trmax:
                # output.write('\n')
                it += 1
                count = 0
            if len(line) > 1:
                output.write(' ')
    print(f'Iter count: {it}')


if __name__=='__main__':
    preprocess(args.tp)