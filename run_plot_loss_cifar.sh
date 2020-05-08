export HDF5_USE_FILE_LOCKING=FALSE 
export CC=/mnt/glusterfs/GVolStrp1/MPI/OMPI311_cu92/bin/mpicc
export py_script_home=/mnt/glusterfs/GVolStrp1/userhomes/weiz/loss-landscape-weiz
export cifar_data_home=/mnt/glusterfs/GVolStrp1/userhomes/weiz/dddl/pytorch/pytorch-cifar/data
if [[ $# -ne 2 ]]; then
    echo "Illegal number of parameters"
    echo "$0 model ckpt_file"
    exit 2
fi
model=$1
ckpt_file=$2
echo "model ${model} ckpt_file ${ckpt_file}"
ln -s ${cifar_data_home} ./
(mpirun -x HDF5_USE_FILE_LOCKING=FALSE -x PATH -x LD_LIBRARY_PATH -n 8 python ${py_script_home}/plot_surface.py --x=-0.1:0.1:51 --y=-0.1:0.1:51 --dataset cifar --model ${model} --model_file ${ckpt_file} --mpi --cuda --dir_type weights --xignore biasbn --xnorm filter --yignore biasbn --ynorm filter --plot --vlevel 0.005 --vmax 3.0 > log.stdout) &> log.stderr
