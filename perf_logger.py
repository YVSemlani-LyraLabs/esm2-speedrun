# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Apache2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time

import torch
import torchmetrics
import torchmetrics.text

from neptune_scale import Run

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from model import MaskedLMOutput

from distributed_config import DistributedConfig

logger = logging.getLogger(__name__)


class PerfLogger:
    """Class to log performance metrics to stdout and Neptune, and print final averaged metrics at the end of training.

    Args:
        dist_config: The distributed configuration.
        args: The arguments.

    Attributes:
        min_loss: The minimum loss seen so far.
    """

    def __init__(
        self, 
        dist_config: DistributedConfig, 
        args: DictConfig,
        total_params: int | None = None,
        trainable_params: int | None = None,
        model_config_json: dict | None = None,
    ):
        """Initialize the logger.
        
        Args:
            dist_config: The distributed configuration.
            args: The arguments.
            total_params: Total number of model parameters.
            trainable_params: Number of trainable model parameters.
            model_config_json: The model config.json dictionary.
        """
        self._dist_config = dist_config
        self._run_config = OmegaConf.to_container(
            args, resolve=True, throw_on_missing=True
        )
        
        # Add parameter counts to config if provided
        if total_params is not None:
            self._run_config["model_total_parameters"] = total_params
        if trainable_params is not None:
            self._run_config["model_trainable_parameters"] = trainable_params
        
        # Add model config.json to config if provided
        if model_config_json is not None:
            self._run_config["model_config_json"] = model_config_json
        self.min_loss = float("inf")
        self.logging_frequency = getattr(args.logger, "frequency", getattr(args, "log_every_n_steps", 50))
        self.train_metrics = torchmetrics.MetricCollection(
            {
                "train/loss": torchmetrics.MeanMetric(),
                "train/grad_norm": torchmetrics.MeanMetric(),
                "train/learning_rate": torchmetrics.MeanMetric(),
                "train/step_time": torchmetrics.MeanMetric(),
                "train/tokens_per_second": torchmetrics.MeanMetric(),
                "train/unpadded_tokens_per_second": torchmetrics.MeanMetric(),
                "train/ppl": torchmetrics.text.Perplexity(ignore_index=-100),
            }
        )
        self.validation_metrics = torchmetrics.MetricCollection(
            {
                "validation/loss": torchmetrics.MeanMetric(),
                "validation/step_time": torchmetrics.MeanMetric(),
                "validation/tokens_per_second": torchmetrics.MeanMetric(),
                "validation/unpadded_tokens_per_second": torchmetrics.MeanMetric(),
                "validation/ppl": torchmetrics.text.Perplexity(ignore_index=-100),
            }
        )
        # We move metrics to a GPU device so we can use torch.distributed to aggregate them before logging.
        self.train_metrics.to(torch.device(f"cuda:{dist_config.local_rank}"))
        self.validation_metrics.to(torch.device(f"cuda:{dist_config.local_rank}"))

        self.previous_step_time = time.perf_counter()

        # initialize neptune run and progress bar
        self.run = None
        self._progress_bar = None
        
        if self._dist_config.is_main_process():
            self.neptune_args = getattr(args, "neptune_init_args", {})
            self.project = self.neptune_args.get("project", None)
            self.name = self.neptune_args.get("name", None)
            
            if self.project is not None and self.name is not None:
                self.run = Run(project=self.project, experiment_name=self.name)
                # log the entire config to neptune for reproducibility
                self.run.log_configs(
                    data=self._run_config,
                    flatten=True,
                    cast_unsupported=True,
                )

            self._progress_bar = tqdm(total=args.num_train_steps, desc="Training")

    def log_step(
        self,
        step: int,
        batch: dict[str, torch.Tensor],
        outputs: MaskedLMOutput,
        grad_norm: float,
        lr: float,
    ):
        """Log a step to the logger and Neptune.

        Args:
            step: The step number.
            batch: The batch of data for the step.
            outputs: The outputs of the step.
            grad_norm: The gradient norm of the step.
            lr: The learning rate of the step.
        """
        num_tokens = batch["input_ids"].numel()
        # 1 is the padding token for ESM-2.
        num_unpadded_tokens = batch["input_ids"][batch["input_ids"] != 1].numel()

        self.min_loss = min(self.min_loss, outputs.loss.item())

        current_time = time.perf_counter()
        step_time = current_time - self.previous_step_time
        self.previous_step_time = current_time

        self.train_metrics["train/loss"].update(outputs.loss)
        self.train_metrics["train/learning_rate"].update(lr)
        self.train_metrics["train/grad_norm"].update(grad_norm)
        self.train_metrics["train/step_time"].update(step_time)
        self.train_metrics["train/tokens_per_second"].update(num_tokens / step_time)
        self.train_metrics["train/unpadded_tokens_per_second"].update(num_unpadded_tokens / step_time)

        # Handle sequence packing for torchmetrics calculation.
        if outputs.logits.dim() < 3:
            outputs.logits = outputs.logits.unsqueeze(0)

        self.train_metrics["train/ppl"].update(outputs.logits, batch["labels"])

        if step % self.logging_frequency == 0 and step > 0:
            metrics = self.train_metrics.compute()
            self.train_metrics.reset()

            metrics["train/global_step"] = torch.tensor(step, dtype=torch.int64)

            if self._dist_config.is_main_process():
                if self.run is not None:
                    self.run.log_metrics(metrics, step=step)
                if self._progress_bar is not None:
                    self._progress_bar.update(self.logging_frequency)
                    self._progress_bar.set_postfix({"loss": metrics["train/loss"].item(), "ppl": metrics["train/ppl"].item()})

            if self._dist_config.local_rank == 0:
                logger.info(", ".join([f"{k.split('/')[1]}: {v:.3g}" for k, v in metrics.items()]))

    def log_validation(
        self, 
        step: int, 
        batch: dict[str, torch.Tensor], 
        outputs: MaskedLMOutput,
    ):
        """Log a validation step to the logger and Neptune."""
        num_tokens = batch["input_ids"].numel()
        # 1 is the padding token for ESM-2.
        num_unpadded_tokens = batch["input_ids"][batch["input_ids"] != 1].numel()

        current_time = time.perf_counter()
        step_time = current_time - self.previous_step_time
        self.previous_step_time = current_time

        self.validation_metrics["validation/loss"].update(outputs.loss)
        self.validation_metrics["validation/step_time"].update(step_time)
        self.validation_metrics["validation/tokens_per_second"].update(num_tokens / step_time)
        self.validation_metrics["validation/unpadded_tokens_per_second"].update(num_unpadded_tokens / step_time)

        # Handle sequence packing for torchmetrics calculation.
        if outputs.logits.dim() < 3:
            outputs.logits = outputs.logits.unsqueeze(0)

        self.validation_metrics["validation/ppl"].update(outputs.logits, batch["labels"])

    def report_validation(self, step: int):
        """Report the validation metrics."""
        metrics = self.validation_metrics.compute()
        self.validation_metrics.reset()

        metrics["validation/global_step"] = torch.tensor(step, dtype=torch.int64)

        if self._dist_config.is_main_process():
            if self.run is not None:
                self.run.log_metrics(metrics, step=step)
            if self._progress_bar is not None:
                self._progress_bar.set_postfix({"validation_loss": metrics["validation/loss"].item(), "validation_ppl": metrics["validation/ppl"].item()})

        if self._dist_config.local_rank == 0:
            logger.info(", ".join([f"{k}: {v:.3g}" for k, v in metrics.items()]))        
        

    def finish(self):
        """Finish the logger and close the progress bar."""
        if not self._dist_config.is_main_process():
            return

        if self.run is not None:
            self.run.wait_for_processing() # finish processing any pending logs before closing
            self.run.close()

        if self._progress_bar is not None:
            self._progress_bar.close()

