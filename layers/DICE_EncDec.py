import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    # When the Encoder is initialized, it receives a list of Encoderlyers in the model
    def __init__(self, List_of_Duplicated_Blocks):
        super(Encoder, self).__init__()
        # Convert the list to a Pytorch encapsulated list of modules
        self.List_of_Duplicated_Blocks = nn.ModuleList(
            List_of_Duplicated_Blocks
        )

    def forward(self, x, routing_weights=None):
        # x: [batch * (channel + 4) * timestep]
        # FTP_Module is the EncoderLayer
        # Because you need to repeat the EncoderLayer, you need to make sure that the input and output shapes of x are the same at each layer
        for FTP_Module in self.List_of_Duplicated_Blocks:
            x = FTP_Module(x, routing_weights)
        return x


class EncoderLayer(nn.Module):
    """
    One encoder layer of the dual-domain model.

    Three parallel paths operate on the same input x [B, C', T]:
      - time_block : channel-INDEPENDENT multi-scale temporal convolution
      - freq_block : channel-DEPENDENT frequency-domain convolution (FACT style)
      - ce_block   : FTP's Channel Enhancement

    The time and frequency paths are weighted per channel by `routing_weights`
    = (w_time, w_freq) produced by the shared AdaptiveRouter. The enabled paths
    are concatenated and linearly fused, then merged with an embedding of the
    raw input (FTP's mechanism for re-injecting the level/DC information the
    block-internal LayerNorms strip out), before the LayerNorm + Conv1D FFN
    tail. Returns [B, C', T] so layers can be stacked.

    Paths are toggled with --use_time_path / --use_freq_path / --use_ce_path.
    Linear_All_Fusion is sized to (d_model * n_branches) so disabled paths leave
    no dead parameters.
    """
    def __init__(self, configs, time_block, freq_block, ce_block):
        super(EncoderLayer, self).__init__()
        self.time_block = time_block
        self.freq_block = freq_block
        self.ce_block = ce_block
        self.activation = F.relu if configs.activation == "relu" else F.gelu

        self.use_time = bool(getattr(configs, 'use_time_path', 1))
        self.use_freq = bool(getattr(configs, 'use_freq_path', 1))
        self.use_ce = bool(getattr(configs, 'use_ce_path', 1))
        self.n_branches = int(self.use_time) + int(self.use_freq) + int(self.use_ce)
        assert self.n_branches >= 1, "EncoderLayer needs at least one path enabled"

        # Layer normalization
        self.norm1 = nn.LayerNorm(configs.d_model)
        self.norm2 = nn.LayerNorm(configs.d_model)

        self.dropout = nn.Dropout(configs.dropout)

        # Linear
        self.Linear_embedding = nn.Linear(configs.seq_len, configs.d_model)
        self.Linear_All_Fusion = nn.Linear(
            configs.d_model * self.n_branches, configs.d_model
        )
        self.Linear_All_Fusion_2 = nn.Linear(configs.d_model * 2, configs.d_model)
        self.Linear_recover_seq_len = nn.Linear(configs.d_model, configs.seq_len)

        # conv
        self.conv1 = nn.Conv1d(
            in_channels=configs.d_model, out_channels=configs.d_ff, kernel_size=1
        )
        self.conv2 = nn.Conv1d(
            in_channels=configs.d_ff, out_channels=configs.d_model, kernel_size=1
        )

    def forward(self, x, routing_weights=None):
        # x: [batch, channel(+4), timestep]
        h_time = self.time_block(x) if self.use_time else None  # [B, C', d_model]
        h_freq = self.freq_block(x) if self.use_freq else None  # [B, C', d_model]
        h_ce = self.ce_block(x) if self.use_ce else None  # [B, C', d_model]

        # Adaptive time/frequency routing: weight the two conv paths per channel.
        if routing_weights is not None:
            w_time, w_freq = routing_weights
            # w_*: [B, C', 1] -> broadcasts over the d_model axis
            if h_time is not None:
                h_time = h_time * w_time
            if h_freq is not None:
                h_freq = h_freq * w_freq

        # The output information of the enabled modules is fused
        branches = [b for b in (h_time, h_freq, h_ce) if b is not None]
        x_tree_module_fusion = torch.cat(branches, dim=-1)  # [B, C', n * d_model]
        x_tree_module_fusion = self.activation(
            self.Linear_All_Fusion(x_tree_module_fusion)
        )  # [B, C', d_model]

        x_embedding = self.Linear_embedding(x)  # [B, C', d_model]

        x_cat_all_fusion = torch.cat(
            (x_embedding, x_tree_module_fusion), dim=-1
        )  # [B, C', d_model * 2]
        x_d_model = self.Linear_All_Fusion_2(x_cat_all_fusion)  # [B, C', d_model]
        x = x_d_model + self.dropout(x_d_model)  # [B, C', d_model]
        y = self.norm1(x)  # [B, C', d_model]
        y = self.dropout(
            self.activation(self.conv1(y.transpose(-1, 1)))
        )  # [B, d_ff, C']
        y = self.dropout(
            self.conv2(y).transpose(-1, 1)
        )  # [B, C', d_model]

        x = self.norm2(x + y)  # [B, C', d_model]
        x = self.Linear_recover_seq_len(x)  # [B, C', seq_len]

        return x  # x: [batch * (channel + 4) * timestep]
