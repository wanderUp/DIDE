import os
import torch
from models import DICE


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {'DIDE': DICE, 'DICE': DICE}
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            # CUDA_VISIBLE_DEVICES remaps the selected physical cards to a
            # zero-based process-local namespace.  Consequently a process
            # restricted to physical GPU 6 must use cuda:0, not cuda:6.
            visible_devices = (
                self.args.devices if self.args.use_multi_gpu else str(self.args.gpu)
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
            device = torch.device('cuda:0')
            if self.args.use_multi_gpu:
                # DataParallel also consumes logical, rather than physical,
                # device indices after CUDA_VISIBLE_DEVICES remapping.
                self.args.device_ids = list(range(len(visible_devices.split(','))))
            print("device: ", device)
            print('Use GPU: cuda:0 (physical GPU(s): {})'.format(visible_devices))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
