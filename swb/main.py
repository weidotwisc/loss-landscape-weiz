import dataloader
import model_loader
import evaluation
import torch
import torch.nn as nn
import argparse
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--model_name',default='swb',type=str,help='models')
parser.add_argument('--model_file', default='plot', type=str, help='models checkpoint')
args = parser.parse_args()


net=model_loader.load(args.model_name, args.model_file, False)
net.cuda()
xent = nn.CrossEntropyLoss()
xent.cuda()
hldLoader=dataloader.get_data_loaders()
loss,frame_acc=evaluation.eval_loss(net, xent, hldLoader, True)
print("loss,{}; acc, {}".format(loss, frame_acc))
# loss,frame_acc=evaluation.eval_loss(net, xent, hldLoader, True) # run it twice to see if i can get dataloader rewind
# print("loss,{}; acc, {}".format(loss, frame_acc))
