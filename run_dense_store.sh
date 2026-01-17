# CUDA_VISIBLE_DEVICES=0 nohup python dense_store.py --file ../../data/vlsp/leaf_chunks_id/legal_chunks_1.json  > logs/log_dense_store_1.log 2>&1 &

# CUDA_VISIBLE_DEVICES=0 nohup python dense_store.py --file ../../data/vlsp/leaf_chunks_id/legal_chunks_2.json  > logs/log_dense_store_2.log 2>&1 &


# CUDA_VISIBLE_DEVICES=1 nohup python dense_store.py --file ../../data/vlsp/leaf_chunks_id/legal_chunks_3.json  > logs/log_dense_store_3.log 2>&1 &


# CUDA_VISIBLE_DEVICES=1 nohup python dense_store.py --file ../../data/vlsp/leaf_chunks_id/legal_chunks_4.json  > logs/log_dense_store_4.log 2>&1 &


CUDA_VISIBLE_DEVICES=1 nohup python dense_store.py --file ../../data/vlsp/leaf_chunks_id/legal_chunks_5.json  > logs/log_dense_store_5.log 2>&1 &
