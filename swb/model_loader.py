# weiz 2020-04-06
# we don't support data_parallel for swb
import swb.model
import swb.cfg as cfg
import os
import torch
def load(model_name, model_file=None, data_parallel=False):
    rnn  = swb.model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
    if model_file:
        assert os.path.exists(model_file), model_file + " does not exist."
        rnn.load_state_dict(torch.load(model_file)) # swb workload always stores state_dict
    rnn.eval()
    return rnn
