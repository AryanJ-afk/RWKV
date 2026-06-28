from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, adjustment
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy('file_system')
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import csv
import threading
import psutil
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')


class ResourceMonitor:
    """
    Background sampler for peak process RSS and (on Apple Silicon) peak MPS
    driver-allocated memory. PyTorch's MPS backend has no built-in
    max_memory_allocated equivalent, so we poll on a thread.
    """
    def __init__(self, device, interval_s=0.1):
        self.device = str(device)
        self.interval_s = interval_s
        self.peak_rss_bytes = 0
        self.peak_mps_bytes = 0
        self._stop = threading.Event()
        self._thread = None
        self._proc = psutil.Process(os.getpid())
        self._has_mps = (
            hasattr(torch, "mps")
            and hasattr(torch.mps, "driver_allocated_memory")
            and self.device.startswith("mps")
        )

    def _loop(self):
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                if rss > self.peak_rss_bytes:
                    self.peak_rss_bytes = rss
                if self._has_mps:
                    mps_b = torch.mps.driver_allocated_memory()
                    if mps_b > self.peak_mps_bytes:
                        self.peak_mps_bytes = mps_b
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._thread = None

def filter_anomalies_by_local_support(pred, min_run_length=3):
    """
    Keep a predicted anomaly point only if there are at least min_run_length
    anomaly points inside a local window centered on that point.

    Example:
    min_run_length = 3  -> window size = 5
    so each point checks [i-2, i-1, i, i+1, i+2]
    and survives if sum(window) >= 3
    """
    if min_run_length <= 1:
        return pred.copy()

    pred = np.asarray(pred).astype(int)
    filtered = pred.copy()

    radius = min_run_length - 1   # for 3 -> radius 2, window size 5

    for i in range(len(pred)):
        if pred[i] == 1:
            left = max(0, i - radius)
            right = min(len(pred), i + radius + 1)
            local_sum = pred[left:right].sum()

            if local_sum < min_run_length:
                filtered[i] = 0

    return filtered

class Exp_Anomaly_Detection(Exp_Basic):
    def __init__(self, args):
        super(Exp_Anomaly_Detection, self).__init__(args)
        self._monitor = None
        self._co2_tracker = None

    def _start_monitoring(self):
        if self._monitor is not None:
            return  # already started
        self._monitor = ResourceMonitor(self.device)
        self._monitor.start()
        try:
            from codecarbon import EmissionsTracker
            out_dir = Path(__file__).resolve().parents[1] / "results"
            out_dir.mkdir(parents=True, exist_ok=True)
            self._co2_tracker = EmissionsTracker(
                project_name="rwkv_anomaly",
                output_dir=str(out_dir),
                log_level="critical",
                save_to_file=True,
                measure_power_secs=30,
                tracking_mode="process",
                allow_multiple_runs=True,
            )
            self._co2_tracker.start()
        except Exception as e:
            print(f"[codecarbon] Skipped — {type(e).__name__}: {e}")
            self._co2_tracker = None

    def _stop_monitoring(self):
        peak_rss_mb = (self._monitor.peak_rss_bytes / 1024**2) if self._monitor else float('nan')
        peak_mps_mb = (self._monitor.peak_mps_bytes / 1024**2) if self._monitor else float('nan')
        if self._monitor is not None:
            self._monitor.stop()
        energy_kwh = float('nan')
        emissions_kg = float('nan')
        duration_s = float('nan')
        if self._co2_tracker is not None:
            try:
                self._co2_tracker.stop()
                d = self._co2_tracker.final_emissions_data
                energy_kwh = float(d.energy_consumed)
                emissions_kg = float(d.emissions)
                duration_s = float(d.duration)
            except Exception as e:
                print(f"[codecarbon] stop() failed — {type(e).__name__}: {e}")
        return {
            "peak_rss_mb": peak_rss_mb,
            "peak_mps_mb": peak_mps_mb,
            "energy_kwh": energy_kwh,
            "emissions_kg": emissions_kg,
            "tracked_duration_s": duration_s,
        }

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
            for i, (batch_x, _) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)

                outputs = self.model(batch_x, None, None, None)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, f_dim:]
                pred = outputs.detach().cpu()
                true = batch_x.detach().cpu()

                loss = criterion(pred, true)
                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        self._start_monitoring()
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)

                outputs = self.model(batch_x, None, None, None)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, f_dim:]
                loss = criterion(outputs, batch_x)
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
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

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        self._start_monitoring()  # no-op if train() already started it
        test_data, test_loader = self._get_data(flag='test')
        train_data, train_loader = self._get_data(flag='train')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        attens_energy = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        self.anomaly_criterion = nn.MSELoss(reduce=False)

        # -------- Model size + FLOPs --------
        n_params = sum(p.numel() for p in self.model.parameters())
        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        try:
            from thop import profile
            import copy
            dummy = torch.zeros(1, self.args.seq_len, self.args.enc_in).float().to(self.device)
            with torch.no_grad():
                macs, _ = profile(copy.deepcopy(self.model), inputs=(dummy, None, None, None), verbose=False)
            flops = 2 * macs   # convention: FLOPs ≈ 2 × MACs
        except Exception as e:
            print(f"[FLOPs] Skipped — {type(e).__name__}: {e}")
            macs, flops = float('nan'), float('nan')

        print(f"Model params: {n_params:,} (trainable: {n_trainable:,})")
        print(f"FLOPs/fwd (1 sample): {flops:,.0f}  |  MACs/fwd: {macs:,.0f}")

        # (1) stastic on the train set
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(train_loader):
                batch_x = batch_x.float().to(self.device)
                # reconstruction
                outputs = self.model(batch_x, None, None, None)
                # criterion
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
                score = score.detach().cpu().numpy()
                attens_energy.append(score)

        attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
        train_energy = np.array(attens_energy)

        # (2) find the threshold
        attens_energy = []
        test_labels = []
        for i, (batch_x, batch_y) in enumerate(test_loader):
            batch_x = batch_x.float().to(self.device)
            # reconstruction
            outputs = self.model(batch_x, None, None, None)
            # criterion
            score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
            score = score.detach().cpu().numpy()
            attens_energy.append(score)
            test_labels.append(batch_y)

        attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
        test_energy = np.array(attens_energy)
        combined_energy = np.concatenate([train_energy, test_energy], axis=0)
        threshold = np.percentile(combined_energy, 100 - self.args.anomaly_ratio)
        #threshold = np.percentile(test_energy, 100 - self.args.anomaly_ratio)
        print("Threshold :", threshold)

        # (3) evaluation on the test set
        pred = (test_energy > threshold).astype(int)
        pred = filter_anomalies_by_local_support(pred, min_run_length=self.args.min_run_length)

        test_labels = np.concatenate(test_labels, axis=0).reshape(-1)
        test_labels = np.array(test_labels)
        gt = test_labels.astype(int)
        
        # -------- Score-based (threshold-independent) metrics --------
        try:
            auc_roc = roc_auc_score(gt, test_energy)
        except ValueError:
            auc_roc = float('nan')

        # -------- RAW metrics --------
        raw_pred = pred.copy()
        raw_gt = gt.copy()

        raw_accuracy = accuracy_score(raw_gt, raw_pred)
        raw_precision, raw_recall, raw_f_score, _ = precision_recall_fscore_support(
            raw_gt, raw_pred, average='binary'
        )


        # -------- Adjusted metrics --------
        adj_gt, adj_pred = adjustment(gt.copy(), pred.copy())

        adj_pred = np.array(adj_pred)
        adj_gt = np.array(adj_gt)

        accuracy = accuracy_score(adj_gt, adj_pred)
        precision, recall, f_score, _ = precision_recall_fscore_support(
            adj_gt, adj_pred, average='binary'
        )

        print("Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}, AUC-ROC : {:0.4f}, AUC-PR : {:0.4f}".format(
            accuracy, precision, recall, f_score, auc_roc
        ))
        
        # =========================
        # CSV experiment logging
        # =========================
        log_dir = Path(__file__).resolve().parents[1] / "results"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "experiment_log.csv"

        # Stop resource/energy tracking now that compute work is done
        usage = self._stop_monitoring()
        print(f"Peak RSS: {usage['peak_rss_mb']:.1f} MB  |  Peak MPS: {usage['peak_mps_mb']:.1f} MB")
        print(f"Energy: {usage['energy_kwh']:.6f} kWh  |  CO2eq: {usage['emissions_kg']:.6f} kg  |  Tracked time: {usage['tracked_duration_s']:.1f} s")

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "setting": setting,
            "task_name": self.args.task_name,
            "model_id": self.args.model_id,
            "model": self.args.model,
            "data": self.args.data,
            "root_path": self.args.root_path,

            # preprocessing / dataset metadata
            "turbine_id": getattr(self.args, "turbine_id", "T06"),
            "feature_mode": getattr(self.args, "feature_mode", "Avg"),
            "failure_window_hours": getattr(self.args, "failure_window_hours", 24),
            "imputation_method": getattr(self.args, "imputation_method", "time_linear_ffill_bfill"),

            # train/test setup
            "seq_len": self.args.seq_len,
            "label_len": self.args.label_len,
            "pred_len": self.args.pred_len,
            "features": self.args.features,
            "enc_in": self.args.enc_in,
            "dec_in": self.args.dec_in,
            "c_out": self.args.c_out,

            # model hyperparameters
            "d_model": self.args.d_model,
            "d_ff": self.args.d_ff,
            "n_heads": self.args.n_heads,
            "e_layers": self.args.e_layers,
            "d_layers": self.args.d_layers,
            "dropout": self.args.dropout,
            "moving_avg": self.args.moving_avg,
            
            # model size / compute
            "n_params": int(n_params),
            "n_trainable_params": int(n_trainable),
            "macs_per_fwd": float(macs),
            "flops_per_fwd": float(flops),

            # runtime resource usage
            "peak_rss_mb": float(usage["peak_rss_mb"]),
            "peak_mps_mb": float(usage["peak_mps_mb"]),
            "energy_kwh": float(usage["energy_kwh"]),
            "emissions_kg_co2eq": float(usage["emissions_kg"]),
            "tracked_duration_s": float(usage["tracked_duration_s"]),

            # optimization
            "batch_size": self.args.batch_size,
            "train_epochs": self.args.train_epochs,
            "patience": self.args.patience,
            "learning_rate": self.args.learning_rate,
            "lradj": self.args.lradj,

            # anomaly config
            "anomaly_ratio": self.args.anomaly_ratio,
            "min_run_length": self.args.min_run_length,
            "threshold": float(threshold),

            # dataset sizes / outputs
            "train_windows": int(len(train_data)),
            "test_windows": int(len(test_data)),
            "raw_pred_points": int(len(raw_pred)),
            "raw_gt_points": int(len(raw_gt)),
            "adjusted_pred_points": int(len(adj_pred)),
            "adjusted_gt_points": int(len(adj_gt)),

            # anomaly counts
            "raw_pred_anomalies": int(raw_pred.sum()),
            "raw_gt_anomalies": int(raw_gt.sum()),
            "adjusted_pred_anomalies": int(adj_pred.sum()),
            "adjusted_gt_anomalies": int(adj_gt.sum()),

            # raw metrics
            "raw_accuracy": float(raw_accuracy),
            "raw_precision": float(raw_precision),
            "raw_recall": float(raw_recall),
            "raw_f1": float(raw_f_score),

            # adjusted metrics
            "adjusted_accuracy": float(accuracy),
            "adjusted_precision": float(precision),
            "adjusted_recall": float(recall),
            "adjusted_f1": float(f_score),
            
            # score-based (threshold-independent) metrics
            "auc_roc": float(auc_roc)
        }

        write_header = (not log_file.exists()) or (log_file.stat().st_size == 0)
        with open(log_file, "a", newline="") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        print(f"Logged experiment to: {log_file}")

        f = open("result_anomaly_detection.txt", 'a')
        f.write(setting + "  \n")
        f.write("Accuracy : {:0.4f}, Precision : {:0.4f}, Recall : {:0.4f}, F-score : {:0.4f}, AUC-ROC : {:0.4f}, AUC-PR : {:0.4f} ".format(
            accuracy, precision, recall, f_score, auc_roc))
        f.write('\n')
        f.write("Params : {:,}  Trainable : {:,}  FLOPs/fwd : {:,.0f}  MACs/fwd : {:,.0f}".format(
            n_params, n_trainable, flops, macs))
        f.write('\n')
        f.write('\n')
        f.close()
        return
