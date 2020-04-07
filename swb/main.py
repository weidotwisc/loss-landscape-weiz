import dataloader
import model_loader
import evaluation
import torch
import torch.nn as nn
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--model_name',default='swb',type=str,help='models')
parser.add_argument('--model_file', default='plot', type=str, help='models checkpoint')
args = parser.parse_args()


net=load(args.model_name, args.model_file, False)
net.cuda()
xent = nn.CrossEntropyLoss()
xent.cuda()
hldLoader=dataloader.get_data_loaders()
evaluation.eval_loss(net, xent, hldLoader, True)