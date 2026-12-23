import argparse
import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
)

from flowar.checkpoint import EMA

torch.multiprocessing.set_sharing_strategy("file_system")

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def infinite_loader(loader):
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise ValueError(
                "The data loader produced no batches; check files and conditional inputs"
            )


def _clone_to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        args: argparse.Namespace,
        device: torch.device,
        rank: int,
    ):
        self.args = args
        self.device = device
        self.rank = rank
        self.is_main = rank == 0
        self.global_step = 0
        self.best_loss = float("inf")
        self.best_loss_metric = "val/loss" if val_loader is not None else "train/loss"
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.dataset = train_loader.dataset

        self.use_amp = args.use_amp and device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16 if getattr(args, "amp_dtype", "") == "bfloat16" else torch.float16
        )

        self.model = model.to(device)
        self.ddp_bf16_comm = False
        if dist.is_initialized():
            self.model = DDP(
                self.model,
                device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
                bucket_cap_mb=int(getattr(args, "ddp_bucket_cap_mb", 64)),
            )
            if (
                device.type == "cuda"
                and self.use_amp
                and self.amp_dtype == torch.bfloat16
                and bool(getattr(args, "ddp_bf16_comm", True))
            ):
                from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

                self.model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)
                self.ddp_bf16_comm = True

        # DDP broadcasts the initial model parameters before they are copied into EMA.
        self.ema = EMA(self.model, decay=float(getattr(args, "ema_decay", 0.999)))

        self.use_compile = bool(getattr(args, "use_compile", True)) and device.type == "cuda"
        if self.use_compile:
            raw_model = self.model.module if isinstance(self.model, DDP) else self.model
            for block in raw_model.transformer.layers:
                block.compile(dynamic=True)
            raw_model.surface_diff_head.compile(dynamic=True)
            raw_model.curve_diff_head.compile(dynamic=True)

        if self.is_main:
            self.output_dir = Path(args.output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.use_fused_adamw = device.type == "cuda"
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
            eps=args.eps,
            fused=self.use_fused_adamw,
        )

        if args.lr_scheduler == "cosine":
            self.scheduler = get_cosine_with_min_lr_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=args.warmup_steps,
                num_training_steps=args.max_steps,
                min_lr=args.min_lr,
            )
        else:
            self.scheduler = get_constant_schedule_with_warmup(
                self.optimizer, num_warmup_steps=args.warmup_steps
            )

        self.use_wandb = bool(getattr(args, "use_wandb", False)) and WANDB_AVAILABLE and self.is_main
        if self.use_wandb:
            wandb.init(
                entity=args.wandb_entity or None,
                project=args.wandb_project,
                config=vars(args),
                name=args.wandb_run_name,
            )

        self._metrics_log_path = (self.output_dir / "metrics.jsonl") if self.is_main else None

        self.saved_checkpoints: list[Path] = []
        self.async_checkpoint = bool(getattr(args, "async_checkpoint", True))
        self._ckpt_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if (self.is_main and self.async_checkpoint) else None
        )
        self._pending_save: Future | None = None

        self.grad_accum_steps = args.gradient_accumulation_steps
        if self.grad_accum_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")

        self.scaler = torch.amp.GradScaler(
            device.type, enabled=self.use_amp and self.amp_dtype == torch.float16
        )

        # UV-grid geometry representation: frozen VAE that compresses the
        # per-primitive UV grids emitted by the dataset into latents on the fly.
        self.geom_repr = getattr(args, "geom_repr", "bezier")
        self.geom_vae = None
        if self.geom_repr == "uvgrid":
            from flowar.geometry.vae import GeomVAE

            self.geom_vae = GeomVAE(
                surf_ckpt=getattr(args, "geom_vae_surf_ckpt", "abc_vae_surf.pt"),
                edge_ckpt=getattr(args, "geom_vae_edge_ckpt", "abc_vae_edge.pt"),
                z_scale=float(getattr(args, "geom_vae_z_scale", 1.0)),
                device=self.device,
            )
            if self.is_main:
                print(
                    f"✅ UV-grid geom_repr: VAE latents (surf 48 / curve 12), "
                    f"z_scale={self.geom_vae.z_scale}"
                )

        if self.is_main:
            if self.use_amp:
                print(f"✅ Mixed precision enabled: {self.amp_dtype}")
            if self.use_compile:
                print("✅ torch.compile enabled (Transformer blocks + Flow heads, dynamic=True)")
            if self.use_fused_adamw:
                print("✅ Fused AdamW + foreach EMA enabled")
            if self.ddp_bf16_comm:
                print("✅ DDP BF16 gradient compression hook enabled")
            if self.async_checkpoint:
                print("✅ Async background checkpointing enabled")
            if self.grad_accum_steps > 1:
                print(f"✅ Gradient accumulation steps: {self.grad_accum_steps}")

        self._val_call_count = 0

    def _move_optimizer_state_to_device(self):
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(self.device)

    def load_checkpoint(self, checkpoint_path: str):
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model

        model_sd = checkpoint.get("model_state_dict")
        if model_sd is None:
            # Fallback: use ema_state_dict or treat checkpoint as bare state_dict
            model_sd = checkpoint.get("ema_state_dict")
        if model_sd is None:
            if any(k.startswith(("transformer.", "text_embed.", "text_head.")) for k in checkpoint):
                model_sd = checkpoint
            else:
                raise KeyError("Checkpoint missing key: model_state_dict")
        raw_model.load_state_dict(model_sd, strict=True)

        ema_sd = checkpoint.get("ema_state_dict")
        if ema_sd is not None:
            self.ema.model.load_state_dict(ema_sd, strict=True)
        else:
            self.ema.model.load_state_dict(raw_model.state_dict(), strict=True)

        weights_only = bool(getattr(self.args, "resume_weights_only", False))

        if not weights_only:
            if bool(getattr(self.args, "resume_load_optimizer", True)):
                opt_sd = checkpoint.get("optimizer_state_dict")
                if opt_sd is not None:
                    self.optimizer.load_state_dict(opt_sd)
                    self._move_optimizer_state_to_device()
                if self.scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
                    self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

            if bool(getattr(self.args, "resume_load_scheduler", True)):
                sch_sd = checkpoint.get("scheduler_state_dict")
                if sch_sd is not None:
                    self.scheduler.load_state_dict(sch_sd)

            if bool(getattr(self.args, "resume_load_dataset", False)):
                ds_sd = checkpoint.get("dataset_state_dict")
                if ds_sd is not None and hasattr(self.dataset, "load_state_dict"):
                    self.dataset.load_state_dict(ds_sd)

            self.global_step = int(checkpoint.get("step", 0))
            self.ema.num_updates = self.global_step
            # Older checkpoints tracked training loss, even when validation was enabled.
            saved_metric = checkpoint.get("best_loss_metric", "train/loss")
            self.best_loss = (
                float(checkpoint.get("best_loss", float("inf")))
                if saved_metric == self.best_loss_metric
                else float("inf")
            )
            self._val_call_count = int(
                checkpoint.get(
                    "val_call_count",
                    self.global_step // max(1, int(getattr(self.args, "val_steps", 500))),
                )
            )

        if self.is_main:
            if weights_only:
                print(f"✅ Loaded pretrained weights from {ckpt_path} (weights only)")
            else:
                print(
                    f"✅ Resumed from {ckpt_path} | step={self.global_step} | "
                    f"best {self.best_loss_metric}={self.best_loss:.8f}"
                )

    def _build_checkpoint_payload(self) -> dict:
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model
        checkpoint = {
            "step": self.global_step,
            "best_loss": self.best_loss,
            "best_loss_metric": self.best_loss_metric,
            "val_call_count": self._val_call_count,
            "args": vars(self.args),
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": self.ema.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
        }
        if hasattr(self.dataset, "state_dict"):
            checkpoint["dataset_state_dict"] = self.dataset.state_dict()
        return checkpoint

    def _prepare_inputs(self, batch) -> dict:
        return batch.to(self.device).model_inputs(self.geom_vae)

    def _compute_loss(self, ce, surface_mse, curve_mse):
        ce_mean = (
            ce.mean() if ce is not None and len(ce) > 0 else torch.tensor(0.0, device=self.device)
        )
        surf_mean = (
            surface_mse.mean()
            if surface_mse is not None and len(surface_mse) > 0
            else torch.tensor(0.0, device=self.device)
        )
        curv_mean = (
            curve_mse.mean()
            if curve_mse is not None and len(curve_mse) > 0
            else torch.tensor(0.0, device=self.device)
        )
        loss = ce_mean + surf_mean + curv_mean
        if loss == 0:
            raise ValueError("All losses are None!")
        return loss, ce_mean, surf_mean, curv_mean

    def train_step(self, batch, is_accumulating: bool) -> torch.Tensor:
        packed_data = self._prepare_inputs(batch)
        ctx = (
            self.model.no_sync()
            if (is_accumulating and isinstance(self.model, DDP))
            else nullcontext()
        )

        with ctx:
            with autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(**packed_data)
                loss, ce_mean, surf_mean, curv_mean = self._compute_loss(*outputs)
            scaled_loss = loss / self.grad_accum_steps
            if self.scaler.is_enabled():
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if not is_accumulating:
            grad_clip = getattr(self.args, "gradient_clip", 1.0)
            if self.scaler.is_enabled():
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                previous_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= previous_scale:
                    self.scheduler.step()
                    self.ema.update(self.model, step=self.global_step)
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self.ema.update(self.model, step=self.global_step)
            self.optimizer.zero_grad(set_to_none=True)

        return torch.stack((loss.detach(), ce_mean.detach(), surf_mean.detach(), curv_mean.detach()))

    def _log_metrics(self, metrics: dict, step: int) -> None:
        if not self.is_main:
            return
        if self.use_wandb:
            wandb.log(metrics, step=step)
        if self._metrics_log_path is not None:
            record = {"step": step, **metrics}
            with self._metrics_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def _wait_pending_save(self) -> None:
        if self._pending_save is not None:
            self._pending_save.result()
            self._pending_save = None

    def train(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        data_iter = infinite_loader(self.train_loader)
        pbar = tqdm(
            range(self.global_step, self.args.max_steps),
            desc="Training",
            disable=not self.is_main,
        )

        logging_steps = max(1, int(getattr(self.args, "logging_steps", 10)))
        val_steps = max(1, int(getattr(self.args, "val_steps", 1000)))
        save_steps = max(1, int(getattr(self.args, "save_steps", 1000)))

        run_metrics_gpu = torch.zeros(4, device=self.device, dtype=torch.float64)
        step_metrics_gpu = torch.zeros(4, device=self.device, dtype=torch.float64)
        log_count, log_tokens, total_tokens, total_samples = 0, 0, 0, 0
        log_t0 = time.perf_counter()

        last_loss: float | None = None
        try:
            for step in pbar:
                self.global_step = step + 1
                self.dataset.global_step = step
                step_metrics_gpu.zero_()

                for micro_step in range(self.grad_accum_steps):
                    batch = next(data_iter)
                    n_tok = batch.get_token_num()
                    total_samples += batch.sample_num()
                    total_tokens += n_tok
                    log_tokens += n_tok

                    is_accumulating = micro_step < self.grad_accum_steps - 1
                    metrics_t = self.train_step(batch, is_accumulating)
                    step_metrics_gpu += metrics_t.double()

                if self.grad_accum_steps > 1:
                    step_metrics_gpu /= self.grad_accum_steps
                run_metrics_gpu += step_metrics_gpu
                log_count += 1

                is_log_step = self.global_step % logging_steps == 0 or self.global_step == self.args.max_steps
                is_save_step = self.global_step % save_steps == 0

                if self.is_main and (is_log_step or (is_save_step and self.val_loader is None)):
                    avg_vals = (run_metrics_gpu / max(1, log_count)).tolist()
                    last_loss = float(step_metrics_gpu[0].item())
                    elapsed = max(1e-6, time.perf_counter() - log_t0)
                    ms_per_step = (elapsed / max(1, log_count)) * 1000.0
                    tok_per_sec = log_tokens / elapsed
                    lr = self.scheduler.get_last_lr()[0]

                    pbar.set_postfix(
                        {
                            "loss": f"{avg_vals[0]:.4f}",
                            "ce": f"{avg_vals[1]:.4f}",
                            "surf": f"{avg_vals[2]:.4f}",
                            "curv": f"{avg_vals[3]:.4f}",
                            "lr": f"{lr:.2e}",
                            "ms": f"{ms_per_step:.0f}",
                        }
                    )

                    if is_log_step:
                        self._log_metrics(
                            {
                                "train/loss": avg_vals[0],
                                "train/ce": avg_vals[1],
                                "train/surf_mse": avg_vals[2],
                                "train/curv_mse": avg_vals[3],
                                "train/lr": lr,
                                "train/tokens": total_tokens,
                                "train/samples": total_samples,
                                "train/ms_per_step": ms_per_step,
                                "train/tokens_per_sec_rank0": tok_per_sec,
                            },
                            step=self.global_step,
                        )
                        run_metrics_gpu.zero_()
                        log_count = 0
                        log_tokens = 0
                        log_t0 = time.perf_counter()

                selection_loss = last_loss if self.val_loader is None else None
                if self.val_loader is not None and (
                    self.global_step % val_steps == 0 or self.global_step == self.args.max_steps
                ):
                    val_metrics = self.validate()
                    selection_loss = val_metrics["val/loss"]
                    if self.is_main:
                        print(
                            f"\n[Step {self.global_step}] Val loss: {val_metrics['val/loss']:.4f} "
                            f"(ce={val_metrics['val/ce']:.4f}, "
                            f"surf_x={val_metrics['val/surf_x_mse']:.5f}, "
                            f"curv_x={val_metrics['val/curv_x_mse']:.5f})"
                        )
                        self._log_metrics(val_metrics, step=self.global_step)
                        log_t0 = time.perf_counter()

                if self.is_main:
                    if is_save_step:
                        self.save_checkpoint(selection_loss)
                    elif self.val_loader is not None and selection_loss is not None:
                        self.save_checkpoint(selection_loss, best_only=True)

            if self.is_main:
                if last_loss is None and self.val_loader is None:
                    last_loss = float(step_metrics_gpu[0].item())
                self.save_checkpoint(last_loss if self.val_loader is None else None, final=True)
                self._wait_pending_save()
                if self.use_wandb:
                    wandb.finish()
                print(f"\nTraining complete! Best {self.best_loss_metric}: {self.best_loss:.4f}")
        finally:
            if self._ckpt_executor is not None:
                self._wait_pending_save()
                self._ckpt_executor.shutdown(wait=True)

    @torch.no_grad()
    def validate(self) -> dict:
        self._val_call_count += 1
        self.ema.model.eval()
        was_training = self.model.training
        self.model.eval()
        totals = torch.zeros(7, device=self.device, dtype=torch.float64)
        rng_devices = [self.device] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(12345 + self.rank)
                for index, batch in enumerate(self.val_loader):
                    if index >= self.args.max_val_batches:
                        break
                    with autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        ce, s_loss, c_loss, s_x_mse, c_x_mse = self.ema.model(
                            **self._prepare_inputs(batch), return_x_mse=True
                        )
                        losses = self._compute_loss(ce, s_loss, c_loss)
                    sx = (
                        s_x_mse.mean()
                        if s_x_mse is not None and len(s_x_mse) > 0
                        else torch.tensor(0.0, device=self.device)
                    )
                    cx = (
                        c_x_mse.mean()
                        if c_x_mse is not None and len(c_x_mse) > 0
                        else torch.tensor(0.0, device=self.device)
                    )
                    totals[:6] += torch.stack((*losses, sx, cx)).double()
                    totals[6] += 1
            if dist.is_initialized():
                dist.all_reduce(totals)
            if totals[6] == 0:
                raise ValueError("Validation produced no batches; check its split and inputs")
            means = (totals[:6] / totals[6]).tolist()
            return dict(
                zip(
                    (
                        "val/loss",
                        "val/ce",
                        "val/surf_mse",
                        "val/curv_mse",
                        "val/surf_x_mse",
                        "val/curv_x_mse",
                    ),
                    means,
                )
            )
        finally:
            self.model.train(was_training)

    def save_checkpoint(
        self, current_loss: float | None = None, final: bool = False, *, best_only: bool = False
    ):
        """Save state; only a fresh loss for the selected metric can update the best model."""
        is_best = (
            current_loss is not None
            and math.isfinite(current_loss)
            and current_loss < self.best_loss
        )
        if best_only and not is_best:
            return

        self._wait_pending_save()

        if is_best:
            self.best_loss = current_loss

        checkpoint = self._build_checkpoint_payload()
        save_path = (
            None
            if best_only
            else self.output_dir
            / ("checkpoint_final.pt" if final else f"checkpoint_step_{self.global_step}.pt")
        )
        best_path = (self.output_dir / "checkpoint_best.pt") if is_best else None

        old_ckpt: Path | None = None
        if not final and not best_only and save_path is not None:
            self.saved_checkpoints.append(save_path)
            if len(self.saved_checkpoints) > getattr(self.args, "save_total_limit", 3):
                old_ckpt = self.saved_checkpoints.pop(0)

        if is_best and self.use_wandb:
            wandb.run.summary["best_loss"] = self.best_loss

        metric_name = self.best_loss_metric

        def _write_files(payload: dict) -> None:
            if save_path is not None:
                _atomic_torch_save(payload, save_path)
                print(f"\n💾 Saved checkpoint: {save_path}")
            if best_path is not None:
                _atomic_torch_save(payload, best_path)
                print(f"🏆 New best model! {metric_name}: {current_loss:.8f}")
            if old_ckpt is not None and old_ckpt.exists():
                old_ckpt.unlink()
                print(f"🗑️ Removed old checkpoint: {old_ckpt}")

        if self._ckpt_executor is not None and not final:
            cpu_payload = _clone_to_cpu(checkpoint)
            self._pending_save = self._ckpt_executor.submit(_write_files, cpu_payload)
        else:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            _write_files(checkpoint)
