"""
Training loop for the TOTEM time-domain VQ-VAE.

From the paper (eq. 1):
  L = L_rec + L_vq + beta * L_cmt
  L_rec = (1/N) * sum_i ||x_i - x_hat_i||^2

RevIN is built into the model: encode() normalizes, decode() denormalizes.
So the reconstruction loss is computed on the original (unnormalized) signal.

Training procedure:
  1. Initialize codebook from encoder outputs
  2. Warmup: first few epochs train encoder/decoder only (no VQ loss)
  3. After warmup: re-init codebook from updated encoder, enable full loss
"""

import os
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .vqvae_model import TOTEMVQVAE


class SignalDataset(Dataset):
    """Simple wrapper: stores signals as tensors, returns signal only."""

    def __init__(self, signals):
        """signals: list of (C, T) or (T,) tensors/arrays"""
        self.signals = signals

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        sig = self.signals[idx]
        if not isinstance(sig, torch.Tensor):
            sig = torch.tensor(sig, dtype=torch.float32)
        sig = sig.float()
        if sig.ndim == 1:
            sig = sig.unsqueeze(0)  # (1, T)
        return sig


def _eval_epoch(model, loader, device):
    model.eval()
    total_recon = 0.0
    total_vq = 0.0
    n_batches = 0

    with torch.no_grad():
        for signal in loader:
            if isinstance(signal, (tuple, list)):
                signal = signal[0]
            signal = signal.to(device, non_blocking=True)

            _, recon_loss, vq_loss, _ = model.forward_with_norm_loss(signal, use_vq=True)

            total_recon += recon_loss.item()
            total_vq += vq_loss.item()
            n_batches += 1

    avg_recon = total_recon / max(n_batches, 1)
    avg_vq = total_vq / max(n_batches, 1)
    ppl = model.last_perplexity.item() if getattr(model, "last_perplexity", None) is not None else 0.0
    return avg_recon, avg_vq, ppl


def train_totem_vqvae(
    train_dataset: Dataset,
    val_dataset: Dataset = None,
    *,
    dataset_name: str = "unknown",
    # model hypers
    in_channels: int = 1,
    hidden_dim: int = 128,
    latent_dim: int = 64,
    num_embeddings: int = 512,
    commitment_cost: float = 0.25,
    num_residual_layers: int = 2,
    residual_hidden_size: int = 64,
    # kept for backward compat:
    n_multiscale_blocks: int = None,
    # training hypers
    epochs: int = 50,
    warmup_epochs: int = 5,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    patience: int = 15,
    print_every: int = 5,
    # normalization stats (no longer needed — RevIN handles it)
    global_mean: float = 0.0,
    global_std: float = 1.0,
    # misc
    save_dir: str = "ckpts/totem_vqvae",
    device: str = "cuda",
    num_workers: int = 4,
):
    """Train TOTEM VQ-VAE with RevIN and time-domain reconstruction."""
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=True, drop_last=False)

    model = TOTEMVQVAE(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        num_embeddings=num_embeddings,
        commitment_cost=commitment_cost,
        num_residual_layers=num_residual_layers,
        residual_hidden_size=residual_hidden_size,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[TOTEM-VQVAE] params={n_params:,}  device={device}")
    print(f"[TOTEM-VQVAE] train={len(train_dataset)}  "
          f"val={len(val_dataset) if val_dataset else 0}")

    # ── Step 1: Initialize codebook from encoder outputs ──
    print(f"[TOTEM-VQVAE] Initializing codebook from encoder outputs...")
    model.init_codebook_from_data(train_loader, device, n_batches=50)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                           T_max=epochs)

    best_val_loss = math.inf
    bad_epochs = 0
    best_epoch = 0

    print(f"[TOTEM-VQVAE] training  |  "
          f"codebook={num_embeddings}  latent_dim={latent_dim}  "
          f"hidden_dim={hidden_dim}  residual_layers={num_residual_layers}  "
          f"residual_hidden={residual_hidden_size}  patience={patience}  "
          f"warmup={warmup_epochs}  RevIN=True")

    for epoch in range(1, epochs + 1):
        model.train()
        total_recon = 0.0
        total_vq = 0.0
        n_batches = 0

        in_warmup = (epoch <= warmup_epochs)

        for batch in train_loader:
            signal = batch[0] if isinstance(batch, (tuple, list)) else batch
            signal = signal.to(device, non_blocking=True)

            # 1) warmup bypasses VQ entirely
            # 2) recon loss is in normalized space (inside model.forward_with_norm_loss)
            _, recon_loss, vq_loss, _ = model.forward_with_norm_loss(
                signal, use_vq=(not in_warmup)
            )

            loss = recon_loss if in_warmup else (recon_loss + vq_loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_recon += recon_loss.item()
            total_vq += (0.0 if in_warmup else vq_loss.item())
            n_batches += 1

        scheduler.step()

        avg_train_recon = total_recon / max(n_batches, 1)
        avg_train_vq = total_vq / max(n_batches, 1)

        # Re-initialize codebook after warmup
        if epoch == warmup_epochs:
            print(f"[TOTEM-VQVAE] Warmup done. Re-initializing codebook...")
            model.init_codebook_from_data(train_loader, device, n_batches=50)

        if val_loader is not None:
            val_recon, val_vq, val_ppl = _eval_epoch(model, val_loader, device)
            val_total = val_recon + val_vq
        else:
            val_recon = avg_train_recon
            val_vq = avg_train_vq
            val_ppl = model.last_perplexity.item() if model.last_perplexity is not None else 0.0
            val_total = val_recon + val_vq

        if epoch == 1 or epoch == epochs or epoch % print_every == 0 or epoch == warmup_epochs + 1:
            warmup_tag = " [warmup]" if in_warmup else ""
            print(f"  epoch {epoch:>3}/{epochs}{warmup_tag}  "
                  f"train_recon={avg_train_recon:.5f} train_vq={avg_train_vq:.5f}  |  "
                  f"val_recon={val_recon:.5f} val_vq={val_vq:.5f}  "
                  f"val_ppl={val_ppl:.1f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"bad={bad_epochs}/{patience}")

        if not in_warmup:
            if val_total < best_val_loss:
                best_val_loss = val_total
                best_epoch = epoch
                bad_epochs = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_val_loss,
                    "in_channels": in_channels,
                    "latent_dim": latent_dim,
                    "hidden_dim": hidden_dim,
                    "num_embeddings": num_embeddings,
                    "num_residual_layers": num_residual_layers,
                    "residual_hidden_size": residual_hidden_size,
                    "commitment_cost": commitment_cost,
                    "dataset_name": dataset_name,
                }, os.path.join(save_dir, "best.pt"))
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                print(f"[TOTEM-VQVAE] Early stopping at epoch {epoch} "
                      f"(no improve for {patience}). best_val_loss={best_val_loss:.5f}@{best_epoch}")
                break

    # Reload best
    best_ckpt_path = os.path.join(save_dir, "best.pt")
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        print(f"[TOTEM-VQVAE] Loaded best checkpoint from epoch {ckpt['epoch']} "
              f"(val_loss={ckpt['loss']:.5f})")

    print(f"[TOTEM-VQVAE] done. best_val_loss={best_val_loss:.5f}@{best_epoch}  "
          f"saved to {save_dir}")
    return model