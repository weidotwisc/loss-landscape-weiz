export HDF5_USE_FILE_LOCKING=FALSE 
py_script_home=/mnt/glusterfs/GVolStrp1/userhomes/weiz/loss-landscape-weiz
model_home=/mnt/glusterfs/GVolStrp1/userhomes/weiz/nips2020/visualization/swb300_models/sync_bs256_16L
(mpirun -x HDF5_USE_FILE_LOCKING=FALSE -x PATH -x LD_LIBRARY_PATH -n 8 \
python ${py_script_home}/plot_hessian_eigen.py \
--x=-0.1:0.1:5 --y=-0.1:0.1:5 \
--dataset swb300 --model swb --model_file ${model_home}/0.rnn \
--mpi --cuda --dir_type weights --xignore biasbn --xnorm filter --yignore biasbn --ynorm filter \
--plot --vmax 20 > sync_2D_hess_0.rnn.log) &> sync_2D_hess_0.rnn.log.err