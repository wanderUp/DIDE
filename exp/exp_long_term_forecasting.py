from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import json
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        # Record the training configuration alongside the checkpoint.
        with open(os.path.join(path, 'args.json'), 'w', encoding='utf-8') as f:
            json.dump(vars(self.args), f, default=str)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        # === Efficiency tracking ===
        self.epoch_time_avg = 0.0
        self.total_train_time = 0.0
        epoch_count = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)  # x: [batch * timestep * channel
                batch_y = batch_y.float().to(self.device)  # y: [batch * timestep + 48 * channel]
                if 'PEMS' in self.args.data or 'Solar' in self.args.data:
                    batch_x_mark = None
                    batch_y_mark = None
                else:
                    batch_x_mark = batch_x_mark.float().to(self.device)  # x_mark: [batch * timestep * 4]
                    batch_y_mark = batch_y_mark.float().to(self.device)  # y_mark: [batch * timestep + 48 * 4]

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:,
                                           :]).float()  # Create an all-zero tensor that predicts the step size
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(
                    self.device)  # [batch * (timestep + 48) * channel] Put together the first 48 known values and the predicted 96 values

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp,
                                                 batch_y_mark)  # [batch * pred_len * channel]

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        # Add auxiliary losses (routing balance)
                        if hasattr(self.model, 'aux_loss') and self.model.aux_loss > 0:
                            loss = loss + self.args.aux_loss_weight * self.model.aux_loss
                        train_loss.append(loss.item())
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)  # input model

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    loss = criterion(outputs, batch_y)
                    # Add auxiliary losses (routing balance)
                    if hasattr(self.model, 'aux_loss') and self.model.aux_loss > 0:
                        loss = loss + self.args.aux_loss_weight * self.model.aux_loss
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

            epoch_cost = time.time() - epoch_time
            self.epoch_time_avg += epoch_cost
            self.total_train_time += epoch_cost
            epoch_count += 1
            print("Epoch: {} cost time: {:.2f}s".format(epoch + 1, epoch_cost))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        if epoch_count > 0:
            self.epoch_time_avg = self.epoch_time_avg / epoch_count
        print("Average epoch time: {:.2f}s".format(self.epoch_time_avg))

        # === Efficiency: collect metrics after training ===
        self.total_train_time = self.total_train_time
        self.ms_per_iter = (self.total_train_time / (epoch_count * train_steps)) * 1000 if epoch_count > 0 and train_steps > 0 else 0.0
        # Count parameters
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        # GPU memory
        if torch.cuda.is_available():
            self.max_memory_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            self.max_memory_mb = 0
        print("Params: {:.2f}M (trainable: {:.2f}M), Train GPU memory: {:.0f}MB, ms/iter: {:.3f}".format(
            self.n_params / 1e6, self.n_trainable / 1e6, self.max_memory_mb, self.ms_per_iter))

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def export_visualization(self, setting, test_loader):
        """Dump the frequency-path coupling tensors behind the interpretability figures.

        Called from test() when --export_vis is set. Only COMPACT quantities are
        written: the dense C' x C' x F coupling is never materialised because for
        C'=887, F=49 it would be ~154 MB in float32. Consumers rebuild a single
        period from A and W_f (FreqClusterMix.coupling(bin_idx)), which covers
        every figure we need.

        Output goes to run_results/vis_coupling_{data}.npz so different settings
        and datasets can be compared side by side.
        """
        freq_blocks = self.model.freq_blocks()
        if not freq_blocks:
            print("  [vis] skipped: no frequency path enabled")
            return

        try:
            batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(test_loader))
        except StopIteration:
            print("  [vis] skipped: empty test loader")
            return

        batch_x = batch_x.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        dec_inp = torch.zeros_like(
            batch_y[:, -self.args.pred_len:, :]).float().to(self.device)

        was_training = self.model.training
        self.model.eval()
        self.model.set_vis_collection(True)
        try:
            with torch.no_grad():
                self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        finally:
            # Read everything out before clearing, so a mid-way failure still
            # leaves the model in a clean state.
            stats = [(b.stats if b.stats is not None else {}) for b in freq_blocks]
            router = self.model.vis_router_weights
            self.model.set_vis_collection(False)
            if was_training:
                self.model.train()

        payload = {}
        for i, st in enumerate(stats):
            for key, val in st.items():
                payload['L{}_{}'.format(i, key)] = val.detach().cpu().numpy()
        if router is not None:
            w_time, w_freq = router          # each [B, C', 1]
            payload['router_w'] = torch.cat(
                [w_time.mean(dim=0), w_freq.mean(dim=0)], dim=-1
            ).detach().cpu().numpy()

        if not payload:
            print("  [vis] skipped: nothing collected "
                  "(mode may be ci, or the freq path is off)")
            return

        # Bin index -> period is seq_len / bin; the plot script derives it.
        payload['bins'] = np.arange(self.args.seq_len // 2 + 1)
        payload['seq_len'] = np.array(self.args.seq_len)
        payload['data'] = np.array(str(self.args.data))
        payload['setting'] = np.array(str(setting))

        if not os.path.exists('./run_results'):
            os.makedirs('./run_results')
        out = './run_results/vis_coupling_{}.npz'.format(self.args.data)
        np.savez_compressed(out, **payload)
        print("  [vis] wrote {} ({:.1f} KB, {} arrays)".format(
            out, os.path.getsize(out) / 1024, len(payload)))

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'), map_location=self.device))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()

        # === Efficiency: inference speed & memory ===
        n_test_samples = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        inf_start = time.time()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                n_test_samples += batch_x.size(0)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if self.args.output_attention:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                    else:
                        outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]),
                                        axis=0)  # input shape : [batch * timestep * channel
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]),
                                        axis=0)  # pd shape: [xxx,xxx,xxx,xxx,xxx,]  (n,) One-dimensional array  input[0, :, -1] shape : Predicted 96 OT target values
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # === Efficiency: inference speed & memory ===
        inf_time = time.time() - inf_start
        n_batches = len(test_loader)
        self.inf_ms_per_batch = (inf_time / n_batches) * 1000 if n_batches > 0 else 0
        self.inf_ms_per_sample = (inf_time / n_test_samples) * 1000 if n_test_samples > 0 else 0
        if torch.cuda.is_available():
            self.inf_max_memory_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            self.inf_max_memory_mb = 0

        # === Efficiency: FLOPs estimation via thop ===
        self.flops_str = 'N/A'
        try:
            from thop import profile, clever_format
            dummy_x = torch.randn(1, self.args.seq_len, self.args.enc_in).to(self.device)
            has_time_feat = not ('PEMS' in self.args.data or 'Solar' in self.args.data)
            dummy_x_mark = torch.randn(1, self.args.seq_len, 4).to(self.device) if has_time_feat else None
            dummy_dec = torch.zeros(1, self.args.label_len + self.args.pred_len, self.args.dec_in).to(self.device)
            dummy_y_mark = torch.randn(1, self.args.label_len + self.args.pred_len, 4).to(self.device) if has_time_feat else None
            macs, _ = profile(self.model, inputs=(dummy_x, dummy_x_mark, dummy_dec, dummy_y_mark),
                              verbose=False)
            self.flops_str = clever_format(macs * 2, "%.3f")  # 1 MAC ≈ 2 FLOPs
            print("FLOPs: {}".format(self.flops_str))
        except Exception as e:
            print("  [FLOPs] skip: {}".format(e))

        # === Interpretability export (--export_vis) ===
        if getattr(self.args, 'export_vis', 0):
            try:
                self.export_visualization(setting, test_loader)
            except Exception as e:
                print("  [vis] skip: {}".format(e))

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = -999

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))
        # Extract dataset name from model_id (format: "Dataset_96_predLen")
        dataset_name = self.args.model_id.split('_')[0]
        result_filename = f"result_{dataset_name}.txt"
        f = open(result_filename, 'a')
        f.write(setting + "  \n")
        f.write('mse:{:.6f}, mae:{:.6f}, dtw:{:.4f}'.format(mse, mae, dtw))
        if hasattr(self, 'epoch_time_avg') and self.epoch_time_avg > 0:
            f.write(', avg_epoch_time:{:.2f}s'.format(self.epoch_time_avg))
        # Efficiency metrics
        if hasattr(self, 'ms_per_iter'):
            f.write(', ms/iter:{:.3f}'.format(self.ms_per_iter))
        if hasattr(self, 'n_params') and self.n_params > 0:
            f.write(', params:{:.2f}M'.format(self.n_params / 1e6))
        if hasattr(self, 'max_memory_mb') and self.max_memory_mb > 0:
            f.write(', train_mem:{:.0f}MB'.format(self.max_memory_mb))
        if hasattr(self, 'inf_ms_per_sample'):
            f.write(', inf_ms/sample:{:.3f}'.format(self.inf_ms_per_sample))
        if hasattr(self, 'inf_max_memory_mb') and self.inf_max_memory_mb > 0:
            f.write(', inf_mem:{:.0f}MB'.format(self.inf_max_memory_mb))
        if hasattr(self, 'flops_str') and self.flops_str != 'N/A':
            f.write(', flops:{}'.format(self.flops_str))
        f.write(', batch_size:{}'.format(self.args.batch_size))
        if torch.cuda.is_available():
            f.write(', gpu:{}'.format(torch.cuda.get_device_name(self.device)))
        f.write('\n')
        f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        # # Delete the true pred file
        # os.remove(folder_path + 'true.npy')
        # os.remove(folder_path + 'pred.npy')
        #
        #
        # # Checkpoint deletion
        # folder_path = './checkpoints/' + setting
        # shutil.rmtree(folder_path)
        # print(f"Delete already {folder_path}")



        return
