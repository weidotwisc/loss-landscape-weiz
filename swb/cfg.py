seed      = 10598

type_     = 'LSTM'
inN       = 260
hidN      = 512
layerN    = 6
projN     = 256
outN      = 32000

seqN      = 21
batchN    = 256
clip      = 10.0
dropout   = 0.25

lr           = 1.0
momentum     = 0.9
dampening    = 0
weight_decay = 0
nesterov     = True

paramDir  = 'param'
rank=0 #added by weiz 2020-02-07


# trainData = '/mnt/glusterfs/GVolStrp1/userhomes/weiz/data/SPEECH/trn_300hr.hdf5'
# heldData  = '/mnt/glusterfs/GVolStrp1/userhomes/weiz/data/SPEECH/hld_300hr.hdf5'
# indexFile = '/mnt/glusterfs/GVolStrp1/userhomes/weiz/data/SPEECH/trn_300hr.idx'
trainData = '/userhomes/weiz/data/SPEECH/trn_300hr.hdf5'
heldData  = '/userhomes/weiz/data/SPEECH/hld_300hr.hdf5'
indexFile = '/userhomes/weiz/data/SPEECH/trn_300hr.idx'
