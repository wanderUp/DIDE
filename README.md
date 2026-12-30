# DIDE

Multivariate time series forecasting with channel-independent temporal convolutions,
frequency-dependent coupling in a learned cluster space, adaptive routing and
adaptive soft-threshold channel enhancement (AST-CE).

## Setup

Use a Python 3.10+ environment with PyTorch installed for your CPU or CUDA version.
Run the following commands from the repository root.

~~~bash
python -m pip install -r requirements.txt
python run.py --help
~~~

The model entry point is `models/DICE.py` (the original implementation name).
Both `--model DIDE` and `--model DICE` load the same model.
The training loop is in `exp/exp_long_term_forecasting.py`. Data splitting,
normalization and sliding windows are implemented in `data_provider/data_loader.py`.
Install `thop` optionally to enable FLOP estimates during evaluation.

## Data

Place the benchmark files under `dataset/` before running the scripts.

- ETT: `ETT-small/ETTh1.csv`, `ETT-small/ETTh2.csv`, `ETT-small/ETTm1.csv`, `ETT-small/ETTm2.csv`
- Electricity, traffic, weather: `electricity/electricity.csv`, `traffic/traffic.csv`, `weather/weather.csv`
- Solar: `Solar/solar_AL.txt` (comma-separated numeric rows without a header)
- PEMS: `PEMS/PEMS03.npz`, `PEMS/PEMS04.npz`, `PEMS/PEMS07.npz`, `PEMS/PEMS08.npz` (array key `data`, first feature)

For multivariate custom CSV files, put the timestamp in the `date` column,
use numeric feature columns and set `--target` to the name of the target column.
The loader fits the standardization statistics on the training split.
ETT uses chronological 12/4/4 month splits (30 days per month). Custom CSV and
Solar use approximately 70/10/20 percent and PEMS uses 60/20/20 percent.
Each window contains `seq_len` past observations and the next `pred_len` targets.

## Training and evaluation

Example for ETTh1 with a 96-step input and a 96-step forecast:

~~~bash
python run.py --task_name long_term_forecast --is_training 1 --model DIDE \
  --model_id ETTh1_96_96 --data ETTh1 --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_in 7 --c_out 7 --d_model 256 --e_layers 1 \
  --use_adaptive_routing 1 --time_channel_mode ci --freq_channel_mode cluster \
  --freq_clusters 16 --ce_select adaptive --routing_balance_weight 0.01 \
  --batch_size 64 --learning_rate 0.00005 --lradj cosine --train_epochs 70 \
  --patience 3 --num_workers 0 --seed 2026
~~~

For all four prediction lengths, use Bash from the repository root:

~~~bash
gpu=0 seed=2026 bash scripts/long_term_forecast/ETT_script/ETTh1_DIDE.sh
~~~

The dataset scripts provide starting configurations. Adjust the batch size for
available memory. The shared architecture options are in
`scripts/long_term_forecast/_new_arch.sh`. The flag `--time_encoder` disables
calendar features for Solar and PEMS. CUDA is selected automatically when available.

Training evaluates the best validation checkpoint on the test split. Use
`--is_training 0` with the same model ID, seed and configuration to evaluate
a saved checkpoint. Checkpoints and predictions are written to `checkpoints/`
and `results/`. Per-dataset metrics are appended to `result_*.txt`.

## Acknowledgments

The forecasting pipeline follows the [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
conventions. The implementation builds on FTP and uses [RevIN](https://github.com/ts-kim/RevIN).
See the source headers for additional attributions.
