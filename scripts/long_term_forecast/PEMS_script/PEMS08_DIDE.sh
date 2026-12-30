#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

time_encoder_flag="--time_encoder"

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data PEMS \
    --root_path ./dataset/PEMS/ \
    --data_path PEMS08.npz \
    --features M \
    --seq_len 96 \
    --enc_in 170 --dec_in 170 --c_in 170 --c_out 170 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 384 \
    --e_layers 2 \
    --dropout 0.1 \
    --batch_size 10 \
    --learning_rate 0.00006 \
    --train_epochs 70 \
    --patience 14 \
    --gpu $gpu"

echo "==================== PEMS08  pred_len=12 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS08_96_12 \
    --pred_len 12

echo "==================== PEMS08  pred_len=24 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS08_96_24 \
    --pred_len 24

echo "==================== PEMS08  pred_len=48 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS08_96_48 \
    --pred_len 48

echo "==================== PEMS08  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS08_96_96 \
    --pred_len 96

echo
echo "PEMS08 full run finished -> result_PEMS08.txt"
