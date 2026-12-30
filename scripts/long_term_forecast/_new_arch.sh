gpu=${gpu:-0}
time_encoder_flag=${time_encoder_flag:-}
new_arch_args="\
    --model DIDE \
    --dice_num_kernels 4 \
    --use_time_path 1 \
    --use_freq_path 1 \
    --use_ce_path 1 \
    --freq_channel_mode cluster \
    --freq_clusters 16 \
    --freq_gate 0 \
    --time_channel_mode ci \
    --freq_conv_groups depthwise \
    --freq_amp_activation softplus \
    --ce_select adaptive \
    --ce_alpha 1.0 \
    --ce_gamma 0.3 \
    --use_adaptive_routing 1 \
    --routing_type soft \
    --routing_balance_weight 0.01 \
    --seed ${seed:-2026}"
