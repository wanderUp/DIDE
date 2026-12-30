#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTm1 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTm1.csv \
    --features M \
    --seq_len 96 \
    --enc_in 7 --dec_in 7 --c_in 7 --c_out 7 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 256 \
    --e_layers 1 \
    --dropout 0.1 \
    --batch_size 64 \
    --learning_rate 0.00005 \
    --train_epochs 70 \
    --patience 3 \
    --gpu $gpu"

echo "==================== ETTm1  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm1_96_96 \
    --pred_len 96

echo "==================== ETTm1  pred_len=192 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm1_96_192 \
    --pred_len 192

echo "==================== ETTm1  pred_len=336 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm1_96_336 \
    --pred_len 336

echo "==================== ETTm1  pred_len=720 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm1_96_720 \
    --pred_len 720

echo
echo "ETTm1 full run finished -> result_ETTm1.txt"
