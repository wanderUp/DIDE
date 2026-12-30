#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTm2 \
    --root_path ./dataset/ETT-small/ \
    --data_path ETTm2.csv \
    --features M \
    --seq_len 96 \
    --enc_in 7 --dec_in 7 --c_in 7 --c_out 7 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 128 \
    --e_layers 1 \
    --dropout .10 \
    --batch_size 16 \
    --learning_rate 0.00005 \
    --train_epochs 70 \
    --patience 3 \
    --gpu $gpu"

echo "==================== ETTm2  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm2_96_96 \
    --pred_len 96

echo "==================== ETTm2  pred_len=192 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm2_96_192 \
    --pred_len 192

echo "==================== ETTm2  pred_len=336 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm2_96_336 \
    --pred_len 336

echo "==================== ETTm2  pred_len=720 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id ETTm2_96_720 \
    --pred_len 720

echo
echo "ETTm2 full run finished -> result_ETTm2.txt"
