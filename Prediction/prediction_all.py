import os, sys
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch 
from tqdm import tqdm
import numpy as np
import time

sys.path.append('.')
from Prediction.setup import args

def write_all(voc: str, words: list):
    """
    Write the given vocabulary and words to a file.

    Args:
        voc (str): The vocabulary to write.
        words (numpy.ndarray): The words to write.
    """
    # words = words.detach().cpu().numpy()
    with open(args.sp,'a') as file:
        file.write(voc+'\n'+",".join(map(str, words)))
        file.write('\n')


def predict_next(model, tokenizer, input_ids: torch.Tensor) -> list:
    """
    Predicts the probability distribution of the next token given a sequence of input tokens.

    Args:
        model (torch.nn.Module): The pre-trained language model to use for prediction.
        tokenizer (transformers.PreTrainedTokenizer): The tokenizer used to encode the input sequence.
        input_ids (torch.Tensor): The input sequence encoded as a tensor of token IDs.

    Returns:
        A list of probabilities for each possible token in the vocabulary.
    """
    # extract the target word for matching
    # target = t[0][-1]

    # run the model, get logits
    outputs = model.forward(input_ids)
    next_token_logits = outputs.logits[0, -1, :]
    # next_token_logits = next_token_logits.to(device)

    # caluculate the probability
    prob = torch.softmax(next_token_logits,dim=0)
    all = []
    for i in prob:
        all.append(i.item())
    return all
    # target_prob = prob[target].item()

    # # make judgements for accuracy
    # guess = torch.argmax(next_token_logits)
    # if guess == target:
    #     acc = True
    # else:
    #     acc = False

    # return [tokenizer.decode(target), target_prob, acc]

def analyze_sent(model, tokenizer, sent: str, device: str):
    """
    Analyzes a given sentence using a pre-trained language model.

    Args:
        model: pre-trained language model
        tokenizer: tokenizer used to encode the input sentence
        sent (str): input sentence to be analyzed
        device (str): device to run the analysis on (e.g. 'cpu', 'cuda')
    """
    model = model.to(device)
    model.eval()
    start_time = time.time()
    # tokenize the input sentence
    input_ids = tokenizer.encode(sent, return_tensors='pt')
    input_ids = input_ids.to(device)

    words_prob = []
    for i in tqdm(range(1,input_ids.shape[-1])):
        if i < 1024:
            words = predict_next(model,tokenizer,input_ids[:,:i])
            voc = tokenizer.decode(input_ids[:,:i+1][0][-1])
            write_all(voc,words)
            del words
        else:
            words = predict_next(model,tokenizer,input_ids[:,i-1023:i])
            voc = tokenizer.decode(input_ids[:,i-1022:i+1][0][-1])
            write_all(voc,words)
            del words
        torch.cuda.empty_cache()
        if i % 100 == 0:
            # print(locals())
            # pdb.set_trace()
            memory_allocated = torch.cuda.memory_allocated()
            memory_cached = torch.cuda.memory_reserved()

            print(f"Memory allocated on GPU: {memory_allocated / (1024**2)} MB")
            print(f"Memory cached on GPU: {memory_cached / (1024**2)} MB")

def analyze(
    text_path: str,
    gpt2_type: str = 'gpt2',
    model = GPT2LMHeadModel.from_pretrained('gpt2'), 
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2'),
    device: str = 'cuda'
    ):
    """
    Analyzes the given text file using the specified GPT-2 model and tokenizer.

    Args:
        text_path (str): The path to the text file to be analyzed.
        gpt2_type (str, optional): The type of GPT-2 model to use. Defaults to 'gpt2'.
        model (GPT2LMHeadModel, optional): The GPT-2 model to use. Defaults to GPT2LMHeadModel.from_pretrained('gpt2').
        tokenizer (GPT2Tokenizer, optional): The tokenizer to use. Defaults to GPT2Tokenizer.from_pretrained('gpt2').
        device (str, optional): The device to use for running the model. Defaults to 'cuda'.
    """
    print(f'Device: {args.device}')
    # Import the model: gpt2
    with open (text_path,'r') as file:
        sent = file.read()
    with open(args.sp,'w'):
        pass
    analyze_sent(model,tokenizer, sent, device)

if __name__=='__main__':
    # input the file as string into sent 
    # sent only stores one sentence
    # model = GPT2LMHeadModel.from_pretrained('model')
    model = GPT2LMHeadModel.from_pretrained(args.type)
    if args.trained == 1:
        print(f'Model numer {args.mn} used')
        model.load_state_dict(torch.load(f'/zfshomes/yyao01/ezzlab/GPT2/Prediction/model/next_pred-{args.mn}.pt',map_location=torch.device(args.device)))
    # model = torch.load('model/trained_model.pt')
    text_path = '/zfshomes/yyao01/ezzlab/GPT2/Prediction/text.txt'
    analyze(text_path=args.tp,gpt2_type=args.type,model=model,device=args.device)
