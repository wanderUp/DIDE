#!/usr/bin/env bash
set -e
source ./scripts/long_term_forecast/_new_arch.sh

common_args="\
    --is_training 1 \
    --task_name long_term_forecast \
    --data custom \
    --root_path ./dataset/traffic/ \
    --data_path traffic.csv \
    --features M \
    --seq_len 96 \
    --enc_in 862 --dec_in 862 --c_in 862 --c_out 862 \
    --lradj cosine \
    --des Exp \
    --itr 1 \
    --d_model 512 \
    --e_layers 1 \
    --dropout 0.1 \
    --batch_size 8 \
    --learning_rate 0.00005 \
    --train_epochs 150 \
    --patience 5  \
    --gpu $gpu"

echo "==================== Traffic  pred_len=96 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Traffic_96_96 \
    --pred_len 96

echo "==================== Traffic  pred_len=192 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Traffic_96_192 \
    --pred_len 192

echo "==================== Traffic  pred_len=336 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Traffic_96_336 \
    --pred_len 336

echo "==================== Traffic  pred_len=720 ===================="
python -u run.py $common_args $new_arch_args $time_encoder_flag \
    --model_id Traffic_96_720 \
    --pred_len 720

echo
echo "Traffic full run finished -> result_Traffic.txt"
