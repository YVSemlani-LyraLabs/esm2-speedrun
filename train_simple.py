#!/usr/bin/env python3
"""
Minimal training script for ESM-like masked language modeling with PyTorch DDP.

- Uses your existing esm2-speedrun components:
  - DistributedConfig (rank, local_rank, world_size env handling)
  - create_dataloader (train iterator + finite validation loader)
  - model dynamic loading from JSON config in args.model_tag/args.config_name
  - AdamW and linear warmup scheduler via provided kwargs
- Provides a straightforward train loop, validation loop, and simple multi-GPU logging.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Any

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.nn.parallel import DistributedDataParallel as DDP

from dataset import create_dataloader
from distributed_config import DistributedConfig
from scheduler import get_linear_schedule_with_warmup
from model import EsmConfig, EsmForMaskedLM
from perf_logger import PerfLogger


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
torch.manual_seed(42)

def build_model_from_json(model_dir: Path, config_name: str):
    """
    Load a minimal JSON config and instantiate EsmForMaskedLM from model.py using EsmConfig.
    """
    with open(model_dir / f"{config_name}.json", "r") as f:
        raw_config = json.load(f)
    return EsmForMaskedLM(EsmConfig(**raw_config))


def _move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _ddp_average_loss(loss: torch.Tensor) -> float:
    """
    Average a scalar loss value across all processes.
    """
    if not dist.is_initialized():
        return float(loss.item())
    loss_detached = loss.detach()
    dist.all_reduce(loss_detached, op=dist.ReduceOp.AVG)
    return float(loss_detached.item())


def _ddp_sum(value: torch.Tensor) -> float:
    """
    Sum a scalar tensor across all processes and return as float on every rank.
    """
    if not dist.is_initialized():
        return float(value.item())
    tensor = value.detach()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def _ddp_weighted_mean_over_labels(mean_loss: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute a global weighted mean loss across GPUs, weighting by the number of valid
    (non-ignored) labels. This avoids bias when each rank masks a different number of tokens.
    """
    # Count local valid labels (labels != -100)
    local_count = (labels != -100).sum()
    # Convert to float for safe multiplication/division
    local_count_f = local_count.to(dtype=torch.float32)
    # Local numerator is mean * count (since loss is already reduced as mean over valid labels)
    local_sum = mean_loss.detach().to(dtype=torch.float32) * local_count_f

    if dist.is_initialized():
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_count_f, op=dist.ReduceOp.SUM)

    global_count = float(local_count_f.item())
    global_sum = float(local_sum.item())
    if global_count == 0.0:
        return float("nan")
    return global_sum / global_count


@hydra.main(config_path="hydra_config", config_name="L0_sanity", version_base="1.2")
def main(args: DictConfig) -> float | None:
    # Distributed init
    dist_config = DistributedConfig()
    device = torch.device(f"cuda:{dist_config.local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(dist_config.local_rank)
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        dist.init_process_group(backend="gloo")

    if dist_config.is_main_process():
        logger.info("DDP initialized: rank=%d world_size=%d", dist_config.rank, dist_config.world_size)

    # Load model from JSON using local EsmConfig/EsmForMaskedLM in model.py
    model_dir = Path(args.model_tag)
    config_name = args.config_name
    model_base = build_model_from_json(model_dir, config_name)
    model_base = model_base.to(device)
    
    # Calculate parameter counts before wrapping in DDP
    total_params = sum(p.numel() for p in model_base.parameters())
    trainable_params = sum(p.numel() for p in model_base.parameters() if p.requires_grad)
    
    # Load model config JSON
    with open(model_dir / f"{config_name}.json", "r") as f:
        model_config_json = json.load(f)
    
    # Wrap model with DDP
    model = DDP(
        model_base,
        device_ids=[dist_config.local_rank],
        output_device=dist_config.local_rank,
        find_unused_parameters=False,
    )

    # Optimizer and scheduler (must be created after DDP wrapping)
    # Respect user-provided AdamW kwargs; keep simple decay/no_decay split for norms/biases
    param_groups = {"decay": {"params": [], "weight_decay": 0.0}, "no_decay": {"params": [], "weight_decay": 0.0}}
    adamw_kwargs = OmegaConf.to_container(args.adamw_kwargs, resolve=True) if "adamw_kwargs" in args else {}
    weight_decay = float(adamw_kwargs.pop("weight_decay", 0.0))
    param_groups["decay"]["weight_decay"] = weight_decay

    for name, param in model.module.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".bias") or "layernorm" in name.lower() or "backbone.C" in name.lower() or "backbone.D" in name.lower():
            param_groups["no_decay"]["params"].append(param)
        else:
            param_groups["decay"]["params"].append(param)

    optimizer = AdamW(list(param_groups.values()), **adamw_kwargs)
    scheduler_kwargs = OmegaConf.to_container(args.lr_scheduler_kwargs, resolve=True) if "lr_scheduler_kwargs" in args else {}
    scheduler = get_linear_schedule_with_warmup(optimizer, **scheduler_kwargs)

    # Dataloaders
    train_iterator = create_dataloader(distributed_config=dist_config, **args.train_dataset)
    val_loader = create_dataloader(distributed_config=dist_config, **args.validation_dataset, is_finite=True)

    # Initialize PerfLogger
    perf_logger = PerfLogger(
        dist_config=dist_config,
        args=args,
        total_params=total_params,
        trainable_params=trainable_params,
        model_config_json=model_config_json,
    )

    # Loop config
    num_train_steps = int(args.num_train_steps)
    validate_every = int(getattr(args, "validate_every_n_steps", 0) or 0)

    # Training
    model.train()
    final_avg_loss = None

    for step in range(num_train_steps):
        batch = next(train_iterator)
        batch = _move_batch_to_device(batch, device)

        # Forward pass with mixed precision.
        with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16):
            outputs = model(**batch)
        
        # Backward pass.
        loss = outputs.loss
        loss.backward()
        
        # Compute and clip gradient norms.
        # Should only be enabled above 3B parameters
        # total_norm = torch.nn.utils.clip_grad_norm_(
        #    model.module.parameters(), max_norm=1.0
        # ).item()
        total_norm = 0.0
        
        # Step optimizer.
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # Multi-GPU weighted mean loss by number of masked (non-ignored) tokens
        avg_loss = _ddp_weighted_mean_over_labels(loss, batch["labels"])
        final_avg_loss = avg_loss
        
        # Log step using PerfLogger
        lr = optimizer.param_groups[0]["lr"]
        perf_logger.log_step(
            step=step,
            batch=batch,
            outputs=outputs,
            grad_norm=total_norm,
            lr=lr,
        )

        # Validation
        if validate_every and step > 0 and (step % validate_every == 0):
            model.eval()

            with torch.no_grad(), torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16):
                for val_batch in val_loader:
                    val_batch = _move_batch_to_device(val_batch, device)
                    val_outputs = model(**val_batch)
                    perf_logger.log_validation(step=step, batch=val_batch, outputs=val_outputs)

            perf_logger.report_validation(step=step)
            model.train()

    # Finish logging
    perf_logger.finish()

    # Cleanup
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    return final_avg_loss


if __name__ == "__main__":
    main()


