# nohup torchrun --nproc_per_node=2 ddp_train.py > logs/ddp_train_512.log 2>&1 &
nohup torchrun --nproc_per_node=2 ddp_train_hn.py > logs/ddp_train_hn_512.log 2>&1 &