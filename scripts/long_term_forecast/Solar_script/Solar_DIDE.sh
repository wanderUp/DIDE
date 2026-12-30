#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

time_encoder_flag="--time_encoder"

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data Solar \
    --root_path ./dataset/Solar/ \
    --data_path solar_AL.txt \
    --features M \
    --seq_len 96 \
    --enc_in 137 --dec_in 137 --c_in 137 --c_out 137 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 1024 \
    --e_layers 1 \
    --dropout 0.1 \
    --batch_size 64 \
    --learning_rate 0.00005 \
    --train_epochs 70 \
    --patience 5 \
    --gpu $gpu"

echo "==================== Solar  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Solar_96_96 \
    --pred_len 96

echo "==================== Solar  pred_len=192 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Solar_96_192 \
    --pred_len 192

echo "==================== Solar  pred_len=336 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Solar_96_336 \
    --pred_len 336

echo "==================== Solar  pred_len=720 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Solar_96_720 \
    --pred_len 720

echo
echo "Solar full run finished -> result_Solar.txt"
