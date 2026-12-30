import argparse
import os

import torch
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.print_args import print_args
import random
import numpy as np
import time

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DIDE forecasting')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, choices=['DIDE', 'DICE'], default='DIDE',
                        help='DIDE (legacy name: DICE)')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M]; M:multivariate predict multivariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_in', type=int, default=7, help='channel size')
    parser.add_argument('--c_out', type=int, default=7, help='channel size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--d_core', type=int, default=512, help='dimension of core')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')

    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--is_use_adaptive_stride',type=int ,default=0,help='use adaptive stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--adaptive_norm', type=int, default=3, help='adaptive_norm')
    parser.add_argument('--unit_patch_len', type=int, default='4',
                        help='Used to determine the Patch length')
    parser.add_argument('--local_and_global_adaptive_level', type=int, default=4,
                        help='local and global module adaptive frequency')
    parser.add_argument('--local_and_global_parallel_or_serial', type=str, default='serial',
                        help='local_and_global_parallel_or_serial')
    parser.add_argument('--channel_mix_information_adaptive_level', type=int, default=4,
                        help='channel_mix_information_adaptive_frequency')
    parser.add_argument('--channel_mix_information_parallel_or_serial', type=str, default='serial',
                        help='local_and_global_parallel_or_serial')

    # === New: Time-frequency routing ===
    parser.add_argument('--use_adaptive_routing', type=int, default=0,
                        help='Enable adaptive time-frequency routing; 1: enabled, 0: disabled')
    parser.add_argument('--routing_type', type=str, default='soft',
                        help='Routing type: soft (weighted sum) or hard (discrete selection)')
    parser.add_argument('--routing_balance_weight', type=float, default=0.01,
                        help='Weight for routing load balance loss (set 0 to disable). '
                             'This is the effective coefficient on the balance term.')
    parser.add_argument('--aux_loss_weight', type=float, default=1.0,
                        help='Outer multiplier applied to the whole auxiliary-loss accumulator. '
                             'Kept at 1.0 so that each term carries its own weight '
                             '(e.g. routing_balance_weight) instead of being scaled twice.')

    # === New: Dual-domain (time / frequency) convolution paths ===
    parser.add_argument('--dice_num_kernels', type=int, default=4,
                        help='Number of DIDE base convolution kernels. Empty kernel lists use odd lengths 1,3,...')
    parser.add_argument('--time_kernel_sizes', type=int, nargs='+', default=[],
                        help='Optional explicit time-path Conv1d kernel lengths. Overrides --dice_num_kernels.')
    parser.add_argument('--time_dilations', type=int, nargs='+', default=[],
                        help='Time-path dilation rates. Empty = AUTO: geometric 1,2,4,... while '
                             '(k-1)*d+1 <= seq_len, so scales adapt to the look-back length. '
                             'Convs run in parallel and are summed; block RF = max((k-1)*d+1).')
    parser.add_argument('--freq_kernel_sizes', type=int, nargs='+', default=[],
                        help='Optional explicit frequency-path Conv1d kernel lengths. Overrides --dice_num_kernels.')
    parser.add_argument('--freq_dilations', type=int, nargs='+', default=[],
                        help='Freq-path dilation rates. Empty = AUTO: geometric 1,2,4,... while it '
                             'fits the HxW variable grid (same mechanism as the time path).')
    parser.add_argument('--use_time_path', type=int, default=1,
                        help='Enable the time-domain conv path; 1: enabled, 0: disabled')
    parser.add_argument('--use_freq_path', type=int, default=1,
                        help='Enable the frequency-domain conv path; 1: enabled, 0: disabled')
    parser.add_argument('--use_ce_path', type=int, default=1,
                        help='Enable the Channel Enhancement path; 1: enabled, 0: disabled')
    parser.add_argument('--freq_conv_groups', type=str, default='depthwise',
                        help='Freq-path Conv2d grouping: depthwise (groups=F) or full (groups=1). '
                             'ONLY used by --freq_channel_mode grid; the cluster and ci mixers '
                             'ignore it.')
    parser.add_argument('--freq_amp_activation', type=str, default='softplus',
                        help='Activation on the frequency amplitude after conv: softplus | abs | none. '
                             'Only applies to the amplitude under --freq_spectrum_repr '
                             'amp_phase / amp_only; softplus is the non-negativity guard that '
                             'stops polar() folding a negative magnitude into phase+pi.')
    parser.add_argument('--freq_spectrum_repr', type=str, default='amp_phase',
                        help='What the frequency path mixes (ablation D): amp_phase (separate '
                             'amplitude and phase mixers -- the phase mixer is what can express '
                             'a propagation lag) | amp_only (only the magnitude is mixed and the '
                             'phase passes through unchanged; no phase mixer is built) | '
                             'real_imag (mix the real and imaginary parts instead)')

    # === Channel-interaction mode per domain (CI/CD allocation) ===
    # The time domain is channel-INDEPENDENT and the frequency domain is
    # channel-DEPENDENT. These two flags exist so the pairing can be swapped for
    # ablation C, which is the evidence for that claim.
    parser.add_argument('--freq_channel_mode', type=str, default='cluster',
                        help='Freq-path channel interaction: cluster (learned soft channel '
                             'clustering with per-bin cluster coupling; permutation-equivariant '
                             'and interpretable) | grid (the pre-redesign FACT-style HxW grid '
                             'conv) | ci (NO cross-channel interaction -- the ablation-C control)')
    parser.add_argument('--freq_clusters', type=int, default=16,
                        help='Number of channel clusters K for --freq_channel_mode cluster. '
                             'Clamped to [1, C\']. The effective channel-coupling matrix at '
                             'frequency bin f is A W_f A^T, of rank <= K.')
    parser.add_argument('--freq_gate', type=int, default=0,
                        help='Add a per-(channel, period) gate to --freq_channel_mode cluster. '
                             'DEFAULT 0: measured, the gate dominates the block parameter count '
                             '(Traffic: 85k of 113k) while the cluster assignment already carries '
                             'the interpretation.')
    parser.add_argument('--time_channel_mode', type=str, default='ci',
                        help='Time-path channel interaction: ci (per-channel depth-wise conv, '
                             'the current behaviour) | cd (cross-channel mixing, parameter-matched '
                             'via --time_mix_rank). Used by ablation C.')
    parser.add_argument('--time_mix_rank', type=int, default=0,
                        help='Rank of the --time_channel_mode cd cross-channel mix. 0 = a full '
                             '1x1 conv (unrestricted CD, C\'^2+C\' params). r>0 = a bottleneck '
                             'C\' -> r -> C\' (2*C\'*r+r+C\' params), which is the '
                             'parameter-matched variant: it keeps CD inside a comparable budget '
                             'so a CI win cannot be dismissed as CD overfitting. Ignored when '
                             '--time_channel_mode is ci.')
    parser.add_argument('--export_vis', type=int, default=0,
                        help='During test(), export interpretability tensors (cluster assignment, '
                             'per-bin coupling basis, mean spectra, router weights) to '
                             'run_results/vis_coupling_{data}.npz; 1: enabled, 0: disabled')
    parser.add_argument('--ce_select', type=str, default='adaptive',
                        help='Channel-Enhancement diffusion: adaptive (deterministic ADAPTIVE Top-K) '
                             'or sample (FTP original stochastic single-channel sampling)')
    parser.add_argument('--ce_alpha', type=float, default=1.0,
                        help='Std-dev multiplier alpha for the adaptive CE threshold (mu + alpha*sigma), '
                             'used when the natural break is not conspicuous')
    parser.add_argument('--ce_gamma', type=float, default=0.3,
                        help='Conspicuousness threshold for the natural break: use the gap-midpoint '
                             'threshold when largest_gap/(max-min) > gamma, else the std-dev threshold')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--time_encoder', action='store_false', help='time_encoder')
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    args.use_gpu = True if torch.cuda.is_available() else False

    print(torch.cuda.is_available())

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    else:
        Exp = Exp_Long_Term_Forecast

    def build_setting(args, ii):
        """Build the experiment setting string (checkpoint dir + result header).

        This string becomes a directory name, so it has to stay under 255 bytes:
        that is the ext4 limit for a single path component and the training
        cluster is Linux.  Two consequences:

        * Tags for parameters the current model never reads (unit_patch_len,
          stride, is_use_adaptive_stride, local_and_global_*, channel_mix_*) are
          no longer emitted.  Those flags still parse, but nothing consumes them,
          so a tag would advertise a difference that does not exist -- and they
          cost ~60 bytes.
        * The dual-domain tags below ARE emitted: without them, runs differing
          only in kernel size or path toggle would share one checkpoint directory
          and silently overwrite each other.  They are abbreviated
          (dw=depthwise, sp=softplus, ad=adaptive, sm=sample, cl/gr/ci=freq
          channel mode, fc=freq clusters, fgt=freq gate, tcm=time channel mode,
          tmr=time mix rank) to fit the budget.
        * The channel-mode tags are CONDITIONAL: _fc/_fgt are only written in
          cluster mode, _tmr only in time-CD mode, because the omitted tag means
          the default.  The mode tags themselves are never omitted -- swapping
          the CI/CD pairing is what ablation C measures, so those runs must land
          in different checkpoint directories.

        Auto-derived dilations are the default, so they emit nothing; an explicit
        list appends _td... / _fd... .
        """
        setting = '{}_id{}_{}_{}_features{}_sl{}_ll{}_pl{}_dm{}_el{}_dr{}_lr{}_bs{}_ar{}_rt{}_rbw{}_iter{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.e_layers,
            args.dropout,
            args.learning_rate,
            args.batch_size,
            args.use_adaptive_routing,
            args.routing_type,
            args.routing_balance_weight,
            ii)
        setting += '_kn{}_tk{}_fk{}_p{}{}{}_fg{}_fa{}_cs{}_ca{}_cg{}'.format(
            args.dice_num_kernels,
            '-'.join(str(k) for k in args.time_kernel_sizes),
            '-'.join(str(k) for k in args.freq_kernel_sizes),
            args.use_time_path,
            args.use_freq_path,
            args.use_ce_path,
            {'depthwise': 'dw'}.get(args.freq_conv_groups, args.freq_conv_groups),
            {'softplus': 'sp'}.get(args.freq_amp_activation, args.freq_amp_activation),
            {'adaptive': 'ad', 'sample': 'sm'}.get(args.ce_select, args.ce_select),
            args.ce_alpha,
            args.ce_gamma)
        # Channel-interaction modes. Tags are emitted CONDITIONALLY: an absent
        # tag means the default value, which keeps the string inside the byte
        # budget (see the note above). The mode itself is always emitted --
        # swapping the pairing is the whole point of ablation C, so two runs
        # differing only in mode must not share a checkpoint directory.
        setting += '_fcm{}'.format(
            {'cluster': 'cl', 'grid': 'gr', 'ci': 'ci'}.get(
                args.freq_channel_mode, args.freq_channel_mode))
        if args.freq_channel_mode == 'cluster':
            setting += '_fc{}'.format(args.freq_clusters)
            if int(args.freq_gate):
                setting += '_fgt1'
        setting += '_tcm{}'.format(args.time_channel_mode)
        if args.time_channel_mode == 'cd':
            setting += '_tmr{}'.format(args.time_mix_rank)
        if getattr(args, 'freq_spectrum_repr', 'amp_phase') != 'amp_phase':
            setting += '_fsr{}'.format(
                {'amp_only': 'ao', 'real_imag': 'ri'}.get(
                    args.freq_spectrum_repr, args.freq_spectrum_repr))
        if args.time_dilations:
            setting += '_td' + '-'.join(str(d) for d in args.time_dilations)
        if args.freq_dilations:
            setting += '_fd' + '-'.join(str(d) for d in args.freq_dilations)
        if len(setting.encode()) > 230:
            print('[warn] setting string is {} bytes; one path component must stay '
                  'under 255 -- shorten --model_id.'.format(len(setting.encode())))
        return setting + '_seed' + str(args.seed)

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = build_setting(args, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()

    else:
        setting = build_setting(args, 0)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
