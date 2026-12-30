import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.dice_config import odd_kernel_sizes
from layers.RevIN import RevIN
from layers.DICE_EncDec import Encoder, EncoderLayer





def adaptive_channel_weights(ratio, alpha=1.0, gamma=0.3, beta=10.0, eps=1e-8):
    """
    Adaptively decide HOW MANY channels are "salient" instead of fixing a K.

    `ratio` is a per-row channel-importance distribution, shape [..., N] (e.g.
    a softmax over the channel axis). Two classic thresholds are computed:

      1) standard-deviation rule: thr_std = mu + alpha * sigma
         ("significantly above average")
      2) natural-break rule: sort descending, locate the largest gap, threshold
         at that gap's midpoint ("the obvious cliff") -- thr_nat

    They are combined by a GATED switch rather than a union/intersection. Each
    rule has a blind spot, so each is trusted exactly where it is reliable:

        gap_ratio = largest_gap / (max - min)
        thr = thr_nat   if gap_ratio > gamma   (the cliff is obvious -> trust it)
              thr_std   otherwise              (smooth row -> trust the std rule)

    A plain union would let the usually-looser thr_nat dominate everywhere,
    making alpha inert; the gate gives each rule real influence. (Verified:
    union left alpha with no effect on 3 of 4 test distributions.)

    There is deliberately NO "keep at least one channel" fallback: on a flat,
    gap-free row the argmax is essentially arbitrary, so forcing it would
    diffuse an effectively random channel and inject noise. The soft gate
    below degrades gracefully to a broad blend instead.

    Selection is applied with a SOFT sigmoid gate sigmoid(beta*(ratio - thr))
    rather than a hard 0/1 mask. That matters: with a hard mask, a row that
    keeps exactly one channel has normalised weight 1, which is constant and
    kills the gradient to the importance scores. The soft gate keeps the
    selection differentiable everywhere while still approximating adaptive
    Top-K (beta controls the sharpness).

    Returns (weights, hard_mask): weights are renormalised and used for the
    diffusion; hard_mask is only for logging the selected-channel count.
    """
    n = ratio.shape[-1]
    if n <= 1:
        w = ratio / ratio.sum(dim=-1, keepdim=True).clamp(min=eps)
        return w, torch.ones_like(ratio)

    # (1) standard-deviation threshold
    mu = ratio.mean(dim=-1, keepdim=True)
    sigma = ratio.std(dim=-1, keepdim=True, unbiased=False)
    thr_std = mu + alpha * sigma

    # (2) natural-break threshold (largest gap, threshold at the gap midpoint)
    sorted_v, _ = torch.sort(ratio, dim=-1, descending=True)   # [..., N]
    gaps = sorted_v[..., :-1] - sorted_v[..., 1:]              # [..., N-1]
    gap_idx = gaps.argmax(dim=-1, keepdim=True)                # [..., 1]
    hi = torch.gather(sorted_v, -1, gap_idx)                   # value above the gap
    lo = torch.gather(sorted_v, -1, gap_idx + 1)               # value below the gap
    thr_nat = 0.5 * (hi + lo)

    # (3) gated combination: trust the cliff only when it is conspicuous
    value_range = (sorted_v[..., :1] - sorted_v[..., -1:]).clamp(min=eps)
    gap_ratio = gaps.max(dim=-1, keepdim=True).values / value_range
    gate_nat = torch.sigmoid(20.0 * (gap_ratio - gamma))       # soft switch
    thr = gate_nat * thr_nat + (1.0 - gate_nat) * thr_std

    hard_mask = (ratio >= thr).to(ratio.dtype)
    gate = torch.sigmoid(beta * (ratio - thr))                 # soft, differentiable
    w = ratio * gate
    return w / w.sum(dim=-1, keepdim=True).clamp(min=eps), hard_mask


class Channel_enhancement(nn.Module):
    """
    Channel enhancement module.

    Embed each channel -> feature-dim softmax gating -> residual -> channel-dim
    importance -> diffuse the salient channels' features to all channels.

    The diffusion step is selectable:
      - 'adaptive' (default): deterministic ADAPTIVE Top-K -- the number of
        salient channels is decided per row by a standard-deviation rule
        intersected with a natural-break rule (see adaptive_channel_weights),
        then the selected channels are combined by a renormalized weighted sum.
      - 'sample': FTP's original stochastic single-channel multinomial sampling
        (kept for ablation; it is non-deterministic even at eval time).
    """

    def __init__(self, configs):
        super(Channel_enhancement, self).__init__()
        self.Linear_Embedding = nn.Linear(configs.seq_len, configs.d_model)
        self.activation = F.relu if configs.activation == "relu" else F.gelu
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.dropout = nn.Dropout(configs.dropout)
        self.Linear_output = nn.Linear(self.d_model, self.d_model)
        self.ce_select = getattr(configs, 'ce_select', 'adaptive')
        self.ce_alpha = float(getattr(configs, 'ce_alpha', 1.0))
        self.ce_gamma = float(getattr(configs, 'ce_gamma', 0.3))
        # running statistic for logging/visualisation (mean selected channels)
        self.last_avg_selected = 0.0

    def forward(self, x):
        # x: [batch * channel+4 * timestep]
        x_embedding = self.Linear_Embedding(x)  # [batch * channel * d_model]
        x_feature_softmax = F.softmax(x_embedding, dim=-1)  # [batch * channel * d_model]
        feature_gated_attention = x_embedding * x_feature_softmax  # [batch * channel * d_model]

        # Residual error
        x_attn = feature_gated_attention + x_embedding  # [batch * channel * d_model]
        x_attn = self.dropout(x_attn)
        channels = x_embedding.shape[1]

        if self.ce_select == 'adaptive':
            # ---- deterministic adaptive Top-K diffusion (soft, differentiable) ----
            xT = x_attn.permute(0, 2, 1)  # [batch, d_model, channel]
            ratio = F.softmax(xT, dim=-1)  # channel importance per (batch, d)
            w, hard_mask = adaptive_channel_weights(ratio, self.ce_alpha, self.ce_gamma)
            # Effective number of contributing channels (participation ratio):
            # 1 for a one-hot diffusion, N for a uniform blend. More faithful
            # than the hard-mask count, which over-reports "1" on flat rows
            # where the soft gate actually blends everything.
            eff = 1.0 / (w ** 2).sum(dim=-1).clamp(min=1e-12)
            self.last_avg_selected = float(eff.mean().item())
            # weighted sum of the salient channels' FEATURES -> broadcast to all channels
            diffused = (xT * w).sum(dim=-1)  # [batch, d_model]
            x_attn = diffused.unsqueeze(1).repeat(1, channels, 1)  # [batch, channel, d_model]
        else:
            # ---- FTP original: stochastic single-channel sampling ----
            ratio = x_attn.permute(0, 2, 1)  # [batch * d_model * channel]
            ratio = F.softmax(ratio, dim=-1)  # [batch * d_model * channel]
            ratio = ratio.reshape(-1, channels)  # [(batch * d_model), channel]
            indices = torch.multinomial(ratio, 1)  # [(batch * d_model), 1]
            indices = indices.reshape(x_embedding.shape[0], -1, 1)  # [batch, d_model, 1]
            indices = indices.permute(0, 2, 1)  # [batch, 1, d_model]
            x_attn = torch.gather(x_attn, 1, indices)  # [batch, 1, d_model]
            x_attn = x_attn.repeat(1, channels, 1)  # [batch, channel, d_model]

        x_attn = self.activation(self.Linear_output(x_attn))  # [batch, channel, d_model]
        return x_attn


class AdaptiveRouter(nn.Module):
    """
    Adaptive time-frequency routing module.
    Produces per-channel routing weights [w_ci, w_cm] that control
    the contribution of Channel-Independent (CI) vs Channel-Mixed (CM)
    branches at each encoder layer.
    """
    def __init__(self, configs):
        super(AdaptiveRouter, self).__init__()
        c_in = configs.enc_in
        if configs.time_encoder:
            c_in = c_in + 4
        self.total_channels = c_in
        self.routing_type = getattr(configs, 'routing_type', 'soft')

        # Lightweight router MLP
        self.router_net = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model // 4),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model // 4, 2),  # [w_ci, w_cm]
        )

    def forward(self, x):
        # x: [batch, channel, timestep]
        weights = self.router_net(x)  # [batch, channel, 2]

        if self.routing_type == 'hard':
            # Gumbel-Softmax for discrete per-channel routing
            if self.training:
                weights = F.gumbel_softmax(weights, tau=1.0, hard=True, dim=-1)
            else:
                idx = weights.argmax(dim=-1, keepdim=True)
                weights = torch.zeros_like(weights).scatter_(-1, idx, 1.0)
        else:
            # Soft routing (continuous weights)
            weights = F.softmax(weights, dim=-1)

        w_ci = weights[:, :, 0:1]  # [batch, channel, 1]
        w_cm = weights[:, :, 1:2]  # [batch, channel, 1]

        # Load balancing auxiliary loss
        ci_frac = w_ci.mean()
        cm_frac = w_cm.mean()
        balance_loss = (ci_frac - 0.5).pow(2) + (cm_frac - 0.5).pow(2)

        return w_ci, w_cm, balance_loss


def auto_dilations(domain, base_k, max_levels=8):
    """
    Derive a geometric dilation set (1, 2, 4, ...) that fits inside `domain`:
    a dilation d is kept while the dilated kernel span (base_k-1)*d + 1 does not
    exceed the domain. This makes the multi-scale coverage adapt automatically
    to whatever look-back length (time path) or grid extent (freq path) it meets,
    so the same code handles seq_len = 96 or 720 without hand-tuned tables.
    """
    dilations = []
    d = 1
    while len(dilations) < max_levels and (base_k - 1) * d + 1 <= domain:
        dilations.append(d)
        d *= 2
    return dilations if dilations else [1]


class TimeChannelMix(nn.Module):
    """
    Cross-channel mixing for the time path -- ablation C's CD arm.

    This is deliberately the ONLY difference between the time path's CI and CD
    variants: the multi-dilated depth-wise temporal convolutions are identical in
    both, so the ablation isolates exactly the channel interaction and nothing
    else. Instantiating it is conditional, so the CI variant carries none of its
    parameters and the ablation table's parameter counts stay honest.

    Two shapes, chosen by --time_mix_rank:
      * rank <= 0 -> a full 1x1 conv: unrestricted cross-channel mixing, at
                     C'^2 + C' parameters.
      * rank r > 0 -> a bottleneck C' -> r -> C', i.e. rank-r mixing at
                     2*C'*r + r + C' parameters. This is how the CD arm is kept
                     within a comparable budget, so a CI win cannot be dismissed
                     with "you gave CD an unfair capacity advantage".

    NOTE the bottleneck only saves parameters when C' > 2r + 1. For narrow
    datasets (ETT has C' = 11) a rank-8 bottleneck costs MORE than the full 1x1
    conv (212 vs 156 params), so use rank 0 there. The saving is what matters on
    the wide ones: at C' = 866 the full mix is 750k params versus 14k at rank 8.
    """
    def __init__(self, configs, total_channels):
        super(TimeChannelMix, self).__init__()
        rank = int(getattr(configs, 'time_mix_rank', 0))
        if rank and rank > 0:
            self.rank = max(1, min(rank, total_channels))
            self.activation = F.relu if configs.activation == "relu" else F.gelu
            self.down = nn.Conv1d(total_channels, self.rank, kernel_size=1)
            self.up = nn.Conv1d(self.rank, total_channels, kernel_size=1)
        else:
            self.rank = 0
            self.mix = nn.Conv1d(total_channels, total_channels, kernel_size=1)

    def forward(self, x):
        # x: [B, C', T]; returns the same shape -- a pure channel-axis mixing.
        if self.rank:
            return self.up(self.activation(self.down(x)))
        return self.mix(x)


class TimeConvBlock(nn.Module):
    """
    Path 1 --- the time-domain path.

    Multi-scale coverage comes from FACT-style MULTI-DILATED convolutions: a
    small base kernel with a set of increasing dilation rates, whose outputs are
    SUMMED. Because the dilated convs run in PARALLEL and are summed, the block's
    receptive field is max((k-1)*d + 1) over the dilation set (it compounds
    across layers), while the parameter count stays ~flat -- one base-kernel
    weight set per dilation. The varying dilation rates instead give dense
    multi-scale sampling: small dilations model local detail, large ones span
    long-range periodic structure.

    When --time_dilations is empty the dilation set is auto-derived from
    seq_len, so the scales grow with the look-back length.

    Channel interaction is chosen by --time_channel_mode:

      * `ci` (default) -- each channel owns a private 1D depth-wise kernel
        (groups = C'), so no cross-channel interaction happens. The whole point
        of the CI/CD split is that temporal shape is a per-sensor property: a
        spike or a ramp in one series says nothing about another series' level at
        the same instant. The one thing CI genuinely cannot express is a LAGGED
        cross-channel coupling (upstream rises, downstream answers k steps
        later) -- and that is exactly what the frequency path's CD arm is for,
        because a lag is a phase difference at a frequency bin where one complex
        combination expresses any delay, whereas a plain time-domain conv would
        need a lag-aligned kernel per channel pair.
      * `cd` -- adds a TimeChannelMix after the conv sum. Provided as the
        ablation-C control that puts cross-channel coupling in the time domain,
        to show empirically that it belongs in the frequency domain instead.
    """
    def __init__(self, configs):
        super(TimeConvBlock, self).__init__()
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model
        self.activation = F.relu if configs.activation == "relu" else F.gelu
        configured_kernel_sizes = getattr(configs, 'time_kernel_sizes', None)
        self.kernel_sizes = (
            list(configured_kernel_sizes)
            if configured_kernel_sizes
            else odd_kernel_sizes(getattr(configs, 'dice_num_kernels', 4))
        )
        # C' includes the 4 time-feature channels when time_encoder is on
        self.time_encoder = getattr(configs, 'time_encoder', False)
        self.total_channels = configs.enc_in + (4 if self.time_encoder else 0)

        # Dilation rates: explicit override, else auto-derived from seq_len.
        self.dilations = list(getattr(configs, 'time_dilations', []) or [])
        if not self.dilations:
            self.dilations = auto_dilations(self.seq_len, max(self.kernel_sizes))

        # NOTE: eager construction. Building these lazily on the first forward
        # would leave them out of the optimizer's param list (silently untrained).
        # Cross product of base kernels x dilation rates.
        # NOTE: identical in BOTH channel modes -- see TimeChannelMix.
        self.convs = nn.ModuleList([
            nn.Conv1d(self.total_channels, self.total_channels,
                      kernel_size=k, dilation=d, padding='same',
                      groups=self.total_channels)
            for k in self.kernel_sizes for d in self.dilations
        ])
        # Effective receptive field (for logging / sanity checks)
        self.receptive_field = max(
            (k - 1) * d + 1 for k in self.kernel_sizes for d in self.dilations
        )

        self.channel_mode = getattr(configs, 'time_channel_mode', 'ci')
        if self.channel_mode == 'cd':
            self.channel_mix = TimeChannelMix(configs, self.total_channels)
        elif self.channel_mode == 'ci':
            self.channel_mix = None
        else:
            raise ValueError(
                "unknown --time_channel_mode {!r}; expected 'ci' or 'cd'".format(
                    self.channel_mode))

        self.norm = nn.LayerNorm(self.seq_len)
        self.dropout = nn.Dropout(configs.dropout)
        self.proj = nn.Linear(self.seq_len, self.d_model)

    def forward(self, x):
        # x: [B, C', T]
        assert x.shape[1] == self.total_channels, \
            "TimeConvBlock expects {} channels, got {}".format(self.total_channels, x.shape[1])
        out = None
        for conv in self.convs:
            o = conv(x)
            out = o if out is None else out + o  # multi-dilated SUM
        if self.channel_mix is not None:
            out = self.channel_mix(out)           # CD: cross-channel mixing
        out = self.activation(self.norm(out))     # LayerNorm over the time axis
        out = self.dropout(out)
        return self.proj(out)                     # [B, C', d_model]


class FreqChannelIndependent(nn.Module):
    """
    Ablation-C control: NO cross-channel interaction in the frequency domain.

    Each channel's spectrum is filtered independently along the frequency axis
    (depth-wise Conv1d, groups = C'), so information never crosses variables.
    It keeps the same multi-dilated frequency-axis coverage as FreqClusterMix,
    so the ONLY difference between the two is whether channels interact -- which
    is exactly the comparison ablation C needs. Instantiated only when
    --freq_channel_mode ci is selected, so the other modes carry none of its
    parameters.
    """
    def __init__(self, configs, n_freq, total_channels):
        super(FreqChannelIndependent, self).__init__()
        configured_kernel_sizes = getattr(configs, 'freq_kernel_sizes', None)
        self.kernel_sizes = (
            list(configured_kernel_sizes)
            if configured_kernel_sizes
            else odd_kernel_sizes(getattr(configs, 'dice_num_kernels', 4))
        )
        self.dilations = list(getattr(configs, 'freq_dilations', []) or [])
        if not self.dilations:
            self.dilations = auto_dilations(n_freq, max(self.kernel_sizes))
        self.convs = nn.ModuleList([
            nn.Conv1d(total_channels, total_channels, k, dilation=d,
                      padding='same', groups=total_channels)
            for k in self.kernel_sizes for d in self.dilations
        ])

    def forward(self, s, A=None):
        # s: [B, C', F]. `A` is accepted and ignored so FreqConvBlock can call
        # every mixer through one signature; this mixer has no channel coupling,
        # which is exactly what makes it the ablation-C control.
        out = None
        for conv in self.convs:
            o = conv(s)
            out = o if out is None else out + o         # multi-dilated SUM
        return out


class FreqChannelClustering(nn.Module):
    """
    The shared soft channel -> cluster basis  A in R^{C' x K}.

    Owned by FreqConvBlock and passed to BOTH the amplitude and the phase mixer,
    so the two paths agree on what the channel groups ARE. That agreement is the
    point: which sensors belong together is a statement about the sensors, not
    about whether you happen to be looking at magnitude or phase. Keeping two
    independent clusterings would let the model give two contradictory answers
    to the same question, and it would make the lag figure incoherent (grouping
    one path's outputs by the other path's groups).

    What stays separate is the COUPLING: the amplitude mixer and the phase mixer
    each learn their own W_f. So the model reports one channel grouping and two
    coupling matrices, and the scientifically interesting comparison -- how the
    phase coupling differs from the amplitude coupling at a given period -- is
    well defined.

    Registered exactly once (here, not on each mixer), so `parameters()` counts
    it once and `state_dict()` holds no duplicate keys.
    """
    def __init__(self, configs, total_channels):
        super(FreqChannelClustering, self).__init__()
        self.total_channels = total_channels
        # K clusters -- never more than there are channels to assign.
        k_requested = int(getattr(configs, 'freq_clusters', 16))
        self.n_clusters = max(1, min(k_requested, total_channels))

        # Small random init: a zero init would make every row identical, which is
        # a saddle, so the clusters must start slightly differentiated or they
        # never separate.
        self.cluster_logits = nn.Parameter(
            torch.zeros(total_channels, self.n_clusters))
        nn.init.normal_(self.cluster_logits, std=0.02)

    def assignment(self):
        """[C', K] soft channel -> cluster membership (each row sums to 1)."""
        return F.softmax(self.cluster_logits, dim=-1)


class FreqClusterMix(nn.Module):
    """
    Channel-DEPENDENT frequency-domain coupling, for ONE spectrum (amplitude or
    phase). The channel grouping A is supplied by the caller; see
    FreqChannelClustering.

    Why this replaces the H x W grid convolution
    --------------------------------------------
    The grid conv reshaped the variable axis into a ceil(sqrt(C')) square in
    plain row-major index order, so "which channels are neighbours" was an
    ARBITRARY permutation of the channel indices -- any claim of the form "these
    sensors resonate together at this period" depended on an ordering that
    carries no meaning. It also padded out to the next perfect square
    (C'=11 -> 16 slots, C'=887 -> 900).

    This block learns the coupling instead. With the shared basis A,

        W_f in R^{K x K}    coupling between clusters at frequency bin f
        C_f = A W_f A^T     the effective C' x C' channel-coupling matrix at f

    `C_f` is the interpretability read-out: entry (i, j) says how much channel j
    feeds channel i at that period, and it is a real matrix that can be plotted
    rather than a slice of an arbitrary grid. It is permutation-EQUIVARIANT by
    construction -- permuting the input channels permutes the rows of A and
    correspondingly permutes `C_f` -- so no arbitrary ordering is assumed.

    Cluster-space responses then get multi-scale coverage from MULTI-DILATED
    depth-wise convolutions ALONG THE FREQUENCY AXIS whose outputs are SUMMED.
    Dilating over frequency bins means dilating over periods, a meaningful
    notion of scale; the grid conv it replaces dilated over an arbitrary 2D
    reshape. The dilation set is auto-derived from n_freq when --freq_dilations
    is empty.

    Because a per-channel lag shows up as a PHASE difference at a frequency bin,
    it is the phase path's W_f that lets a single bin express an arbitrary
    propagation delay -- which is why the lag figure reads the phase coupling.
    """
    def __init__(self, configs, n_freq, total_channels, n_clusters):
        super(FreqClusterMix, self).__init__()
        self.n_freq = n_freq
        self.total_channels = total_channels
        configured_kernel_sizes = getattr(configs, 'freq_kernel_sizes', None)
        self.kernel_sizes = (
            list(configured_kernel_sizes)
            if configured_kernel_sizes
            else odd_kernel_sizes(getattr(configs, 'dice_num_kernels', 4))
        )
        self.n_clusters = int(n_clusters)

        # Per-frequency-bin cluster coupling W_f, shape [F, K, K]. Initialised to
        # the identity so the block starts as the rank-K channel similarity
        # A A^T and learns bin-specific coupling from there.
        init = torch.eye(self.n_clusters).unsqueeze(0).repeat(n_freq, 1, 1)
        init = init + 0.02 * torch.randn(n_freq, self.n_clusters, self.n_clusters)
        self.bin_mix = nn.Parameter(init)

        # Multi-dilated depth-wise conv along the FREQUENCY axis.
        self.dilations = list(getattr(configs, 'freq_dilations', []) or [])
        if not self.dilations:
            self.dilations = auto_dilations(n_freq, max(self.kernel_sizes))
        self.cluster_convs = nn.ModuleList([
            nn.Conv1d(self.n_clusters, self.n_clusters, k, dilation=d,
                      padding='same', groups=self.n_clusters)
            for k in self.kernel_sizes for d in self.dilations
        ])

        # Optional per-(channel, period) gate. OFF by default: measured, it
        # dominates the block's parameter count (Traffic: 85k of 113k) while the
        # cluster grouping plus bin coupling already carry the interpretation.
        self.use_gate = bool(int(getattr(configs, 'freq_gate', 0)))
        if self.use_gate:
            self.gate = nn.Parameter(torch.ones(total_channels, n_freq))
        else:
            self.gate = None

    def coupling(self, A, bin_idx=None):
        """Effective channel coupling  C_f = A W_f A^T  (rank <= K).

        A is the shared [C', K] assignment. With bin_idx=None this returns
        [F, C', C'], which for C'=887 and F=49 is ~154 MB in float32 -- so
        callers that only need one period should pass bin_idx, which returns a
        single [C', C'] matrix.
        """
        if bin_idx is None:
            W = self.bin_mix                            # [F, K, K]
        else:
            W = self.bin_mix[bin_idx].unsqueeze(0)      # [1, K, K]
        C = torch.einsum('ci,fij,dj->fcd', A, W, A)     # [F, C', C']
        return C if bin_idx is None else C[0]

    def forward(self, s, A=None):
        # s: [B, C', F]; A: [C', K] shared cluster basis
        assert A is not None, 'FreqClusterMix needs the shared cluster basis A'
        z = torch.einsum('ck,bcf->bkf', A, s)              # [B, K, F]

        # Per-bin coupling between clusters -- this is where channels interact.
        z = torch.einsum('fij,bjf->bif', self.bin_mix, z)  # [B, K, F]

        conv_out = None
        for conv in self.cluster_convs:
            o = conv(z)
            conv_out = o if conv_out is None else conv_out + o
        z = conv_out                                       # [B, K, F]

        y = torch.einsum('ck,bkf->bcf', A, z)              # [B, C', F]
        if self.gate is not None:
            y = y * self.gate.unsqueeze(0)
        return y


class FreqGridMixer(nn.Module):
    """
    The pre-redesign FACT-style mixer, kept VERBATIM so that
    `--freq_channel_mode grid` reproduces the old behaviour exactly.

    Two reasons to keep it: ablation D compares this arbitrary-grid coupling
    against the learned clustering, and any run started before the redesign
    stays reproducible. It is no longer the default.

    The variable dimension is reshaped into a 2D grid (H x W >= C', row-major
    index order) and a convolution mixes information ACROSS variables at each
    frequency: with `depthwise` there is one kernel per frequency bin
    (groups = F), with `full` one kernel is shared over all bins (groups = 1).
    Both mix across the grid. As in the time path, multi-scale coverage comes
    from MULTI-DILATED small-kernel 2D convolutions whose outputs are SUMMED;
    the dilation set is auto-derived from the grid extent when --freq_dilations
    is empty.
    """
    def __init__(self, configs, n_freq, total_channels):
        super(FreqGridMixer, self).__init__()
        self.n_freq = n_freq
        self.total_channels = total_channels
        configured_kernel_sizes = getattr(configs, 'freq_kernel_sizes', None)
        self.kernel_sizes = (
            list(configured_kernel_sizes)
            if configured_kernel_sizes
            else odd_kernel_sizes(getattr(configs, 'dice_num_kernels', 4))
        )
        self.conv_groups = getattr(configs, 'freq_conv_groups', 'depthwise')

        # 2D grid geometry: H = W = ceil(sqrt(C'))
        self.H = int(math.ceil(math.sqrt(total_channels)))
        self.W = self.H
        self.n_slots = self.H * self.W
        self.n_pad = self.n_slots - total_channels

        # Dilation rates: explicit override, else auto-derived from the grid
        # extent (same mechanism as the time path -- unified multi-dilation).
        self.dilations = list(getattr(configs, 'freq_dilations', []) or [])
        if not self.dilations:
            self.dilations = auto_dilations(max(self.H, self.W), max(self.kernel_sizes))

        groups = self.n_freq if self.conv_groups == 'depthwise' else 1
        self.convs = nn.ModuleList([
            nn.Conv2d(self.n_freq, self.n_freq, k, dilation=d, padding='same', groups=groups)
            for k in self.kernel_sizes for d in self.dilations
        ])

    def _to_grid(self, t):
        # [B, C', F] -> [B, F, H, W]
        t = t.permute(0, 2, 1)                          # [B, F, C']
        if self.n_pad > 0:
            t = F.pad(t, (0, self.n_pad))               # [B, F, n_slots]
        B, Fq, _ = t.shape
        return t.reshape(B, Fq, self.H, self.W)

    def _from_grid(self, t):
        # [B, F, H, W] -> [B, C', F]
        B, Fq, H, W = t.shape
        t = t.reshape(B, Fq, H * W)[:, :, :self.total_channels]  # truncate padding
        return t.permute(0, 2, 1)                       # [B, C', F]

    def forward(self, s, A=None):
        # s: [B, C', F]. `A` is accepted and ignored so FreqConvBlock can call
        # every mixer through one signature; the grid mixer derives its channel
        # structure from the reshape instead.
        g = self._to_grid(s)                            # [B, F, H, W]
        out = None
        for conv in self.convs:
            o = conv(g)
            out = o if out is None else out + o         # multi-dilated SUM
        return self._from_grid(out)                     # [B, C', F]


FREQ_CHANNEL_MODES = ('cluster', 'grid', 'ci')
FREQ_SPECTRUM_REPRS = ('amp_phase', 'amp_only', 'real_imag')


def _build_freq_mixer(configs, n_freq, total_channels, n_clusters):
    """Instantiate the frequency-domain mixer selected by --freq_channel_mode."""
    mode = getattr(configs, 'freq_channel_mode', 'cluster')
    if mode == 'cluster':
        return FreqClusterMix(configs, n_freq, total_channels, n_clusters)
    if mode == 'grid':
        return FreqGridMixer(configs, n_freq, total_channels)
    if mode == 'ci':
        return FreqChannelIndependent(configs, n_freq, total_channels)
    raise ValueError(
        "unknown --freq_channel_mode {!r}; expected one of {}".format(
            mode, FREQ_CHANNEL_MODES))


class FreqConvBlock(nn.Module):
    """
    Path 2 --- the frequency-domain path.

    DFT along the TIME axis, a channel-interaction mixer couples information
    ACROSS variables at each frequency bin, then the spectrum is reconstructed
    and inverse-transformed.

    Two INDEPENDENT choices:

    1. --freq_channel_mode -- HOW channels interact:
       * `cluster` (default) -- a shared soft channel grouping A plus per-bin
         cluster coupling W_f. Interpretable and permutation-equivariant; see
         FreqClusterMix.
       * `grid`              -- the pre-redesign FACT-style H x W grid conv.
       * `ci`                -- no cross-channel interaction; ablation-C control.

    2. --freq_spectrum_repr -- WHAT gets mixed (ablation D):
       * `amp_phase` (default) -- amplitude and phase are mixed by SEPARATE
         mixers. The split is what makes the lag readable: a per-channel lag is
         a phase difference at a frequency bin, so the phase mixer's W_f is what
         can express a propagation delay. Only the amplitude is passed through
         softplus, because polar() silently folds a negative magnitude into
         phase + pi.
       * `amp_only` -- only the magnitude is mixed; the phase is taken from the
         input unchanged. The phase mixer is NOT built, so it leaves no dead
         parameters.
       * `real_imag` -- the real and imaginary parts are mixed instead, by two
         mixers mirroring the amp_phase split.

    In `cluster` mode the channel GROUPING is shared between the two mixers
    (one A) while the COUPLING stays separate (two W_f). See
    FreqChannelClustering for why that is the right split.

    Set `collect_stats = True` before a forward pass to record the mixer
    internals on `self.stats` for the interpretability export.
    """
    def __init__(self, configs):
        super(FreqConvBlock, self).__init__()
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model
        self.activation = F.relu if configs.activation == "relu" else F.gelu
        self.n_freq = self.seq_len // 2 + 1
        self.amp_activation = getattr(configs, 'freq_amp_activation', 'softplus')
        self.time_encoder = getattr(configs, 'time_encoder', False)
        self.total_channels = configs.enc_in + (4 if self.time_encoder else 0)
        self.channel_mode = getattr(configs, 'freq_channel_mode', 'cluster')
        self.spectrum_repr = getattr(configs, 'freq_spectrum_repr', 'amp_phase')
        if self.spectrum_repr not in FREQ_SPECTRUM_REPRS:
            raise ValueError(
                "unknown --freq_spectrum_repr {!r}; expected one of {}".format(
                    self.spectrum_repr, FREQ_SPECTRUM_REPRS))

        # The shared channel grouping -- built only in cluster mode, so the other
        # modes carry none of its parameters.
        if self.channel_mode == 'cluster':
            self.clustering = FreqChannelClustering(configs, self.total_channels)
            n_clusters = self.clustering.n_clusters
        else:
            self.clustering = None
            n_clusters = 0

        # mix_1 / mix_2 are (amplitude, phase) under amp_phase and (real,
        # imaginary) under real_imag. Under amp_only only mix_1 exists, because
        # the phase is not modelled at all.
        self.mix_1 = _build_freq_mixer(configs, self.n_freq, self.total_channels,
                                       n_clusters)
        if self.spectrum_repr == 'amp_only':
            self.mix_2 = None
        else:
            self.mix_2 = _build_freq_mixer(configs, self.n_freq,
                                           self.total_channels, n_clusters)

        self.norm = nn.LayerNorm(self.seq_len)
        self.dropout = nn.Dropout(configs.dropout)
        self.proj = nn.Linear(self.seq_len, self.d_model)

        # Interpretability hook: populated during forward when enabled.
        self.collect_stats = False
        self.stats = None

    @property
    def amp_mix(self):
        """mix_1 under amp_phase/amp_only; the real-part mixer under real_imag."""
        return self.mix_1

    @property
    def pha_mix(self):
        """mix_2 under amp_phase; the imaginary-part mixer under real_imag."""
        return self.mix_2

    def forward(self, x):
        # x: [B, C', T]
        assert x.shape[1] == self.total_channels, \
            "FreqConvBlock expects {} channels, got {}".format(self.total_channels, x.shape[1])
        # torch.fft / polar do not support half precision (AMP) -> run in fp32
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = torch.fft.rfft(x.float(), dim=-1)      # [B, C', F] complex
            A = self.clustering.assignment() if self.clustering is not None else None

            if self.spectrum_repr == 'real_imag':
                mix_2 = self.mix_2
                assert mix_2 is not None, 'real_imag needs both mixers'
                re_out = self.mix_1(xf.real, A)         # [B, C', F]
                im_out = mix_2(xf.imag, A)
                xc = torch.complex(re_out, im_out)      # [B, C', F] complex
                comp_1, comp_2 = re_out, im_out
            else:
                ao = self.mix_1(xf.abs(), A)            # [B, C', F]
                if self.amp_activation == 'softplus':
                    ao = F.softplus(ao)                 # keep amplitude non-negative
                elif self.amp_activation == 'abs':
                    ao = ao.abs()
                # 'none' -> FACT-literal (may yield negative magnitude)

                if self.spectrum_repr == 'amp_only':
                    po = xf.angle()                     # phase NOT modelled
                else:
                    mix_2 = self.mix_2
                    assert mix_2 is not None, \
                        'amp_phase needs a phase mixer (only amp_only skips it)'
                    po = mix_2(xf.angle(), A)

                xc = torch.polar(ao, po)                # [B, C', F] complex
                comp_1, comp_2 = ao, po

            xr = torch.fft.irfft(xc, n=self.seq_len, dim=-1)  # [B, C', T]

        if self.collect_stats:
            self.stats = self._collect(comp_1, comp_2)

        xr = xr.to(x.dtype)
        xr = self.activation(self.norm(xr))
        xr = self.dropout(xr)
        return self.proj(xr)                            # [B, C', d_model]

    def _collect(self, comp_1, comp_2):
        """Record batch-mean spectra and, in cluster mode, the coupling bases.

        Deliberately compact: the dense C' x C' x F coupling tensor is NOT
        materialised (it would be ~154 MB for C'=887). Consumers rebuild a
        single period from A and one W_f via FreqClusterMix.coupling(A, bin_idx).

        BOTH W_f are exported. They are different matrices -- the amplitude
        coupling and the phase coupling of the SAME channel grouping -- and the
        phase one is what carries the propagation lag. Exporting only the
        amplitude one would make the lag figure group one path's outputs by the
        other path's grouping, which is incoherent.
        """
        if self.spectrum_repr == 'real_imag':
            stats = {
                're_out': comp_1.detach().float().mean(dim=0).cpu(),   # [C', F]
                'im_out': comp_2.detach().float().mean(dim=0).cpu(),
            }
        else:
            stats = {
                'amp_out': comp_1.detach().float().mean(dim=0).cpu(),  # [C', F]
                'pha_out': comp_2.detach().float().mean(dim=0).cpu(),
            }
        if self.clustering is not None:
            stats['A'] = self.clustering.assignment().detach().float().cpu()
            for tag, mix in (('amp', self.mix_1), ('pha', self.mix_2)):
                if not isinstance(mix, FreqClusterMix):
                    continue
                stats['W_' + tag] = mix.bin_mix.detach().float().cpu()  # [F, K, K]
                if mix.gate is not None:
                    stats['gate_' + tag] = mix.gate.detach().float().cpu()
        return stats


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.time_encoder = configs.time_encoder
        c_in = configs.enc_in
        affine = configs.affine
        subtract_last = configs.subtract_last
        context_window = configs.seq_len
        target_window = configs.pred_len

        # RevIN
        self.revin = configs.revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # === Adaptive Time-Frequency Routing ===
        # Reuses AdaptiveRouter verbatim: its two logits now read as
        # (w_time, w_freq) instead of (w_ci, w_cm).
        self.use_adaptive_routing = getattr(configs, 'use_adaptive_routing', False)
        self.routing_balance_weight = getattr(configs, 'routing_balance_weight', 0.1)
        if self.use_adaptive_routing:
            self.adaptive_router = AdaptiveRouter(configs)

        # Encoder: three parallel paths -> (time conv, freq conv, channel enhancement).
        # Blocks are only instantiated when their path is enabled, so a disabled
        # path leaves no dead parameters (keeps ablation param counts honest).
        use_time = bool(getattr(configs, 'use_time_path', 1))
        use_freq = bool(getattr(configs, 'use_freq_path', 1))
        use_ce = bool(getattr(configs, 'use_ce_path', 1))
        self.encoder = Encoder(
            [
                EncoderLayer(
                    configs,
                    TimeConvBlock(configs) if use_time else None,
                    FreqConvBlock(configs) if use_freq else None,
                    Channel_enhancement(configs) if use_ce else None,
                ) for l in range(configs.e_layers)
            ],
        )

        # Decoder
        self.to_feature = nn.Linear(self.seq_len, configs.d_model)
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # Interpretability export hook. When collect_vis is set, a forward pass
        # retains the router weights so the test stage can dump them; the
        # frequency blocks are switched on individually via FreqConvBlock's own
        # collect_stats flag. See exp_long_term_forecasting.test().
        self.collect_vis = False
        self.vis_router_weights = None

    def freq_blocks(self):
        """The FreqConvBlock of every encoder layer, in order.

        Used by the interpretability export. Layers whose frequency path is
        disabled have freq_block = None and are skipped, so the returned list
        indexes the enabled blocks, not the layers.
        """
        blocks = []
        for layer in self.encoder.List_of_Duplicated_Blocks:
            block = getattr(layer, 'freq_block', None)
            if block is not None:
                blocks.append(block)
        return blocks

    def set_vis_collection(self, enabled):
        """Turn the interpretability hooks on/off across the whole model."""
        self.collect_vis = bool(enabled)
        for block in self.freq_blocks():
            block.collect_stats = bool(enabled)
            if not enabled:
                block.stats = None
        if not enabled:
            self.vis_router_weights = None

    def forward(self, x, x_mark_enc, x_dec, x_mark_dec):
        # x: [batch * timestep * channel
        # x_mark_enc: [batch * timestep * 4]
        N = x.shape[-1]
        x = x.permute(0, 2, 1)  # [batch * channel * timestep]
        if self.revin:
            x = x.permute(0, 2, 1)  # [batch * timestep * channel]
            x = self.revin_layer(x, 'norm')  # [batch * timestep * channel]
            x = x.permute(0, 2, 1)  # [batch * channel * timestep]

        # cat x and x_mark_enc
        if self.time_encoder:
            if x_mark_enc is not None:
                x = torch.cat([x, x_mark_enc.permute(0, 2, 1)], dim=1)  # [batch * (channel + 4) * timestep]

        routing_info = {}
        self.aux_loss = 0.0
        if self.use_adaptive_routing:
            w_time, w_freq, balance_loss = self.adaptive_router(x)
            routing_info['routing_weights'] = (w_time, w_freq)
            self.aux_loss = self.aux_loss + self.routing_balance_weight * balance_loss
            if self.collect_vis:
                # detach so the export never holds a graph alive
                self.vis_router_weights = (w_time.detach().float(),
                                           w_freq.detach().float())

        x = self.encoder(x, routing_weights=routing_info.get('routing_weights'))
        x = self.to_feature(x)  # [batch * (channel + 4) * d_model]

        x = self.projection(x)  # [batch * (channel + 4) * pred_len]

        if self.revin:
            x = x.permute(0, 2, 1)  # [batch * pred_len * (channel + 4)]
            x = x[:, :, :N]
            x = self.revin_layer(x, 'denorm')  # [batch * pred_len * channel]
            x = x.permute(0, 2, 1)  # [batch * channel * pred_len]
        x = x.permute(0, 2, 1)  # [batch * pred_len * channel]

        return x
