#bash preprocess/build_enemy.sh
#bash preprocess/concurrent/setup_mps.sh
sudo -E env "PATH=$PATH" python preprocess/multi_concurrent.py 0 7 "-gencode=arch=compute_87,code=sm_87"
