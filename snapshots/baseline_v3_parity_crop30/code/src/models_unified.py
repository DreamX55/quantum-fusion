import math
import torch
import torch.nn as nn
import pennylane as qml

try:
    from models_standardized import ConvBlock3D, FiLMModulation3D
    from model_dual_head import ClassificationHead
    from quantum_bottleneck_scalable import ScalableClassicalSurrogateBottleneck
except ImportError:
    from src.models_standardized import ConvBlock3D, FiLMModulation3D
    from src.model_dual_head import ClassificationHead
    from src.quantum_bottleneck_scalable import ScalableClassicalSurrogateBottleneck


class RFFSurrogateBottleneck(nn.Module):
    """
    Random Fourier Feature + Parameter-Matched Classical Surrogate (Pitfall 3 Control).

    Applies a fixed (non-trainable) Random Fourier Feature projection across all N*L inputs
    for full cross-channel trigonometric mixing, followed by an exact (L, N) trainable
    parameter tensor = N*L trainable parameters (0.0000% parameter mismatch vs. PQC).
    """
    def __init__(self, n_qubits=8, n_layers=3, sigma=1.0, seed=42):
        super().__init__()
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        in_dim = self.n_qubits * self.n_layers

        gen = torch.Generator()
        gen.manual_seed(seed)
        w_rff = torch.randn(in_dim, in_dim, generator=gen) * (sigma / math.sqrt(in_dim))
        b_rff = torch.rand(in_dim, generator=gen) * (2.0 * math.pi)
        self.register_buffer("w_rff", w_rff)
        self.register_buffer("b_rff", b_rff)

        self.c_weights = nn.Parameter(torch.randn(self.n_layers, self.n_qubits) * 0.1)

    def forward(self, x):
        # Cross-channel nonlinear trigonometric mixing (0 trainable params)
        rff = math.sqrt(2.0 / self.w_rff.shape[1]) * torch.cos(x @ self.w_rff + self.b_rff)
        rff_reshaped = rff.view(x.shape[0], self.n_layers, self.n_qubits)
        out = (rff_reshaped * self.c_weights).sum(dim=1)
        return torch.tanh(out)


class MLPSurrogateBottleneck(nn.Module):
    """
    Stronger Cross-Channel Nonlinear Classical MLP Surrogate (Pitfall 3 Upper-Bound Control).
    """
    def __init__(self, n_qubits=8, n_layers=3, hidden_dim=16):
        super().__init__()
        in_dim = int(n_qubits) * int(n_layers)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, int(n_qubits)),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


class BatchedQuantumBranchBottleneck(nn.Module):
    """
    Batched N-Qubit, L-Layer Sequential Data Re-uploading Quantum Bottleneck.

    Supports both ideal simulation (default.qubit) and NISQ depolarizing noise (default.mixed),
    using PennyLane parameter broadcasting across the batch dimension.
    """
    def __init__(self, n_qubits=8, n_layers=3, noise_p=0.0):
        super().__init__()
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.q_weights = nn.Parameter(torch.randn(self.n_layers, self.n_qubits) * 0.1)
        self.set_noise(noise_p)

    def set_noise(self, noise_p):
        self.noise_p = float(noise_p)
        if self.noise_p > 0.0:
            self.dev = qml.device("default.mixed", wires=self.n_qubits)
            p = self.noise_p

            @qml.qnode(self.dev, interface="torch", diff_method="backprop")
            def _noisy_circuit(inputs, weights):
                for l in range(self.n_layers):
                    chunk = inputs[..., l * self.n_qubits : (l + 1) * self.n_qubits]
                    qml.AngleEmbedding(chunk, wires=range(self.n_qubits), rotation="Y")
                    qml.BasicEntanglerLayers(weights[l : l + 1], wires=range(self.n_qubits))
                    for w in range(self.n_qubits):
                        qml.DepolarizingChannel(p, wires=w)
                return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

            self.circuit = _noisy_circuit
        else:
            self.dev = qml.device("default.qubit", wires=self.n_qubits)

            @qml.qnode(self.dev, interface="torch", diff_method="backprop")
            def _clean_circuit(inputs, weights):
                for l in range(self.n_layers):
                    chunk = inputs[..., l * self.n_qubits : (l + 1) * self.n_qubits]
                    qml.AngleEmbedding(chunk, wires=range(self.n_qubits), rotation="Y")
                    qml.BasicEntanglerLayers(weights[l : l + 1], wires=range(self.n_qubits))
                return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

            self.circuit = _clean_circuit

    def forward(self, x):
        orig_device = x.device
        x_clean = x.as_subclass(torch.Tensor) if hasattr(x, "as_subclass") else x
        x_cpu = x_clean.cpu()
        w_cpu = self.q_weights.cpu()
        # Cast to float32 on CPU before returning to MPS to avoid MPS Double errors
        q_out = torch.stack(self.circuit(x_cpu, w_cpu), dim=-1).to(dtype=x.dtype)
        return q_out.to(device=orig_device)


class AdaptiveLevel2Router(nn.Module):
    """
    Level 2 Representation-Level Router.
    Outputs per-feature allocation vector alpha in [0, 1]^(B, out_features)
    instead of a single global scalar per patient.
    """
    def __init__(self, in_features=64, out_features=8, hidden_dim=16):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_features),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.router(x)


class UnifiedBraTSDualHeadModel(nn.Module):
    """
    Unified Q-FUSION Architecture (V2) solving Items 3, 4, and 5:
    - GroupNorm 3D CNN encoder (batch-size independent, no train/eval running-stat drift)
    - Parameter-invariant across M in {1, 2, 3, 4} MRI modalities, encoding both mean and cross-modality spread
    - Level 2 per-feature adaptive router (alpha in R^(B x N))
    - Classical controls: element-wise ('elem'), parameter-matched RFF ('rff'), or MLP ('mlp')
    - Pre-FiLM spatial normalization + FiLM conditioning for active segmentation participation
    - Auxiliary 2-class clinical diagnostic head directly fed by bottleneck z'
    """
    VALID_MODES = (
        "classical_elem",
        "classical_rff",
        "classical_mlp",
        "fixed_cq",
        "adaptive_cc_elem",
        "adaptive_cc_rff",
        "adaptive_cc_mlp",
        "adaptive_cq",
    )

    def __init__(
        self,
        branch_mode="adaptive_cq",
        n_qubits=8,
        n_layers=3,
        latent_dim=32,
        num_classes=2,
        noise_p=0.0,
        use_pre_film_norm=True,
    ):
        super().__init__()
        if branch_mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported branch_mode '{branch_mode}'. Expected one of {self.VALID_MODES}")

        self.branch_mode = branch_mode
        self.n_qubits = int(n_qubits)
        self.n_layers = int(n_layers)
        self.latent_dim = int(latent_dim)
        self.q_features = self.n_qubits * self.n_layers
        self.use_pre_film_norm = bool(use_pre_film_norm)

        self.encoder = nn.Sequential(
            ConvBlock3D(1, 8, norm_type="group"),
            ConvBlock3D(8, 16, norm_type="group"),
            ConvBlock3D(16, self.latent_dim, norm_type="group"),
        )
        self.spatial_attn = nn.Conv3d(self.latent_dim, 1, kernel_size=1)
        self.pool_norm = nn.LayerNorm(self.latent_dim * 2)
        self.compressor = nn.Linear(self.latent_dim * 2, self.q_features)

        if branch_mode == "classical_elem":
            self.branch_1 = ScalableClassicalSurrogateBottleneck(n_qubits, n_layers)
        elif branch_mode == "classical_rff":
            self.branch_1 = RFFSurrogateBottleneck(n_qubits, n_layers)
        elif branch_mode == "classical_mlp":
            self.branch_1 = MLPSurrogateBottleneck(n_qubits, n_layers)
        elif branch_mode == "fixed_cq":
            self.branch_1 = BatchedQuantumBranchBottleneck(n_qubits, n_layers, noise_p=noise_p)
        elif branch_mode == "adaptive_cc_elem":
            self.branch_1 = ScalableClassicalSurrogateBottleneck(n_qubits, n_layers)
            self.branch_2 = ScalableClassicalSurrogateBottleneck(n_qubits, n_layers)
            self.router = AdaptiveLevel2Router(self.latent_dim * 2, out_features=n_qubits, hidden_dim=16)
        elif branch_mode == "adaptive_cc_rff":
            self.branch_1 = RFFSurrogateBottleneck(n_qubits, n_layers, seed=42)
            self.branch_2 = RFFSurrogateBottleneck(n_qubits, n_layers, seed=137)
            self.router = AdaptiveLevel2Router(self.latent_dim * 2, out_features=n_qubits, hidden_dim=16)
        elif branch_mode == "adaptive_cc_mlp":
            self.branch_1 = MLPSurrogateBottleneck(n_qubits, n_layers)
            self.branch_2 = MLPSurrogateBottleneck(n_qubits, n_layers)
            self.router = AdaptiveLevel2Router(self.latent_dim * 2, out_features=n_qubits, hidden_dim=16)
        elif branch_mode == "adaptive_cq":
            self.branch_1 = RFFSurrogateBottleneck(n_qubits, n_layers, seed=42)
            self.branch_2 = BatchedQuantumBranchBottleneck(n_qubits, n_layers, noise_p=noise_p)
            self.router = AdaptiveLevel2Router(self.latent_dim * 2, out_features=n_qubits, hidden_dim=16)

        self.pre_film_norm = (
            nn.GroupNorm(4, self.latent_dim, affine=False) if self.use_pre_film_norm else nn.Identity()
        )
        self.film = FiLMModulation3D(in_features=self.n_qubits, num_channels=self.latent_dim)
        nn.init.normal_(self.film.gamma_gen.weight, std=0.1)
        nn.init.normal_(self.film.beta_gen.weight, std=0.1)

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(self.latent_dim, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(16, 8, kernel_size=3, padding=1),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(8, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.cls_head = ClassificationHead(in_features=self.n_qubits, hidden_dim=16, num_classes=num_classes)

    def encode_multimodal(self, x):
        # x: (B, M, D, H, W)
        b, m, _, _, _ = x.shape
        f_list = [self.encoder(x[:, i : i + 1]) for i in range(m)]
        f_stack = torch.stack(f_list, dim=0)  # (M, B, C, d, h, w)
        F = f_stack.mean(dim=0)
        # Preserve modality-peak signal (e.g. T1ce enhancing core) alongside mean spatial map
        F_peak = f_stack.amax(dim=0) if m > 1 else F
        attn_logits = self.spatial_attn(F).view(b, 1, -1)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, 1, d*h*w)
        F_peak_flat = F_peak.view(b, self.latent_dim, -1)
        f_attn_pool = (F_peak_flat * attn_weights).sum(dim=-1)
        if m > 1:
            f_std_flat = f_stack.std(dim=0, unbiased=False).view(b, self.latent_dim, -1)
            f_std_pool = (f_std_flat * attn_weights).sum(dim=-1)
        else:
            f_std_pool = torch.zeros_like(f_attn_pool)
        z_pooled = self.pool_norm(torch.cat([f_attn_pool, f_std_pool], dim=1))
        z_comp = self.compressor(z_pooled)
        return F, z_pooled, z_comp

    def forward(self, x, ablate_mode="normal"):
        b = x.shape[0]
        F, z_pooled, z_comp = self.encode_multimodal(x)

        if self.branch_mode.startswith("adaptive_"):
            z1 = self.branch_1(z_comp)
            z2 = self.branch_2(z_comp)
            alpha = self.router(z_pooled)  # (B, n_qubits)
            z_prime = (1.0 - alpha) * z1 + alpha * z2
        elif self.branch_mode == "fixed_cq":
            z_prime = self.branch_1(z_comp)
            alpha = torch.ones((b, self.n_qubits), device=x.device)
        else:
            z_prime = self.branch_1(z_comp)
            alpha = torch.zeros((b, self.n_qubits), device=x.device)

        F_norm = self.pre_film_norm(F)
        if ablate_mode == "zero_z":
            z_zero = torch.zeros_like(z_prime)
            F_prime = self.film(F_norm, z_zero)
            cls_logits = self.cls_head(z_zero)
        elif ablate_mode == "no_film":
            F_prime = F_norm
            cls_logits = self.cls_head(z_prime)
        else:
            F_prime = self.film(F_norm, z_prime)
            cls_logits = self.cls_head(z_prime)

        seg_mask = self.decoder(F_prime)
        return seg_mask, cls_logits, alpha


def verify_unified_parity():
    counts = {}
    for mode in UnifiedBraTSDualHeadModel.VALID_MODES:
        m = UnifiedBraTSDualHeadModel(branch_mode=mode, n_qubits=8, n_layers=3)
        counts[mode] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"[{mode:<18}] Trainable Params: {counts[mode]:,}")

    assert counts["fixed_cq"] == counts["classical_rff"] == counts["classical_elem"]
    assert counts["adaptive_cq"] == counts["adaptive_cc_rff"] == counts["adaptive_cc_elem"]
    print("[SUCCESS] 0.0000% parameter parity verified for RFF & elem controls vs. Quantum models!")
    return counts


if __name__ == "__main__":
    verify_unified_parity()
