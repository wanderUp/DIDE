#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

time_encoder_flag="--time_encoder"

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data PEMS \
    --root_path ./dataset/PEMS/ \
    --data_path PEMS07.npz \
    --features M \
    --seq_len 96 \
    --enc_in 883 --dec_in 883 --c_in 883 --c_out 883 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 256 \
    --e_layers 3 \
    --dropout 0.15 \
    --batch_size 8 \
    --learning_rate 0.0001 \
    --train_epochs 60 \
    --patience 7 \
    --gpu $gpu"

echo "==================== PEMS07  pred_len=12 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS07_96_12 \
    --pred_len 12

echo "==================== PEMS07  pred_len=24 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS07_96_24 \
    --pred_len 24

echo "==================== PEMS07  pred_len=48 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS07_96_48 \
    --pred_len 48

echo "==================== PEMS07  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id PEMS07_96_96 \
    --pred_len 96

echo
echo "PEMS07 full run finished -> result_PEMS07.txt"
