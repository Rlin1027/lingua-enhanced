"""Training estimation tools for LLM training."""

import math
from typing import Optional
from lingua_enhanced.analysis import LLMConfig, ParameterCounter


class LRScheduleSimulator:
    """Simulate learning rate schedules without torch."""

    def __init__(
        self,
        scheduler: str,
        warmup: int,
        n_steps: int,
        lr: float = 3e-4,
        min_ratio: float = 0.1,
        cycle_length: float = 1.0,
        cosine_theta: float = 1.0,
        decay_fraction: float = 0.1,
        exp_factor: float = 0.5
    ):
        """Initialize LR scheduler simulator.

        Args:
            scheduler: One of "constant", "linear", "inv_sqrt", "cosine", "wsd"
            warmup: Number of warmup steps
            n_steps: Total training steps
            lr: Peak learning rate
            min_ratio: Minimum LR ratio for linear/cosine decay
            cycle_length: Cosine cycle length multiplier
            cosine_theta: Cosine theta parameter
            decay_fraction: WSD decay fraction
            exp_factor: WSD exponential factor
        """
        self.scheduler = scheduler
        self.warmup = warmup
        self.n_steps = n_steps
        self.lr = lr
        self.min_ratio = min_ratio
        self.cycle_length = cycle_length
        self.cosine_theta = cosine_theta
        self.decay_fraction = decay_fraction
        self.exp_factor = exp_factor

        valid_schedulers = {"constant", "linear", "inv_sqrt", "cosine", "wsd"}
        if scheduler not in valid_schedulers:
            raise ValueError(f"scheduler must be one of {valid_schedulers}")

    def get_lr(self, step: int) -> float:
        """Get learning rate at given step."""
        if step < 0:
            return 0.0

        # Warmup phase (all schedulers)
        if step < self.warmup:
            if self.warmup == 0:
                return self.lr
            return self.lr * (step + 1) / self.warmup

        # Post-warmup scheduling
        if self.scheduler == "constant":
            return self.lr

        elif self.scheduler == "linear":
            decay_steps = self.n_steps - self.warmup
            if decay_steps <= 0:
                return self.lr
            progress = (step - self.warmup) / decay_steps
            progress = min(progress, 1.0)
            return self.lr * (1.0 - progress * (1.0 - self.min_ratio))

        elif self.scheduler == "inv_sqrt":
            return self.lr * math.sqrt(self.warmup / max(step, 1))

        elif self.scheduler == "cosine":
            decay_steps = self.n_steps - self.warmup
            if decay_steps <= 0:
                return self.lr
            progress = (step - self.warmup) / decay_steps
            progress = min(progress, 1.0)

            # Cosine annealing with cycle_length and theta
            cos_inner = math.pi * progress * self.cycle_length
            cos_out = math.cos(cos_inner) ** self.cosine_theta
            lr_range = self.lr - (self.lr * self.min_ratio)
            return self.lr * self.min_ratio + lr_range * (1 + cos_out) / 2

        elif self.scheduler == "wsd":
            # Warmup-stable-decay
            stable_steps = int(self.n_steps * (1.0 - self.decay_fraction))

            if step < stable_steps:
                # Stable phase
                return self.lr
            else:
                # Decay phase
                decay_progress = (step - stable_steps) / (self.n_steps - stable_steps)
                decay_progress = min(decay_progress, 1.0)
                return self.lr * math.exp(-self.exp_factor * decay_progress)

        return self.lr

    def generate_schedule(self, num_points: int = 100) -> list[dict]:
        """Generate LR schedule samples.

        Args:
            num_points: Number of points to sample

        Returns:
            List of dicts with step, lr, lr_ratio
        """
        schedule = []
        for i in range(num_points):
            step = int(i * self.n_steps / (num_points - 1)) if num_points > 1 else 0
            step = min(step, self.n_steps - 1)
            lr_val = self.get_lr(step)
            schedule.append({
                "step": step,
                "lr": lr_val,
                "lr_ratio": lr_val / self.lr if self.lr > 0 else 0.0
            })
        return schedule

    def find_lr_at_fraction(self, fraction: float) -> float:
        """Find LR at given fraction of training.

        Args:
            fraction: Fraction of training (0.0 to 1.0)

        Returns:
            Learning rate at that fraction
        """
        step = int(fraction * self.n_steps)
        step = max(0, min(step, self.n_steps - 1))
        return self.get_lr(step)

    @classmethod
    def compare_schedules(
        cls,
        schedulers: list[str],
        n_steps: int,
        warmup: int,
        **kwargs
    ) -> dict:
        """Compare multiple schedulers.

        Args:
            schedulers: List of scheduler names
            n_steps: Total training steps
            warmup: Warmup steps
            **kwargs: Additional scheduler params

        Returns:
            Dict with scheduler comparison data
        """
        comparison = {}
        for sched in schedulers:
            sim = cls(scheduler=sched, warmup=warmup, n_steps=n_steps, **kwargs)
            schedule = sim.generate_schedule(num_points=20)
            comparison[sched] = {
                "schedule": schedule,
                "peak_lr": sim.lr,
                "final_lr": sim.get_lr(n_steps - 1),
                "avg_lr": sum(p["lr"] for p in schedule) / len(schedule)
            }
        return comparison


class MemoryEstimator:
    """Estimate memory requirements for LLM training."""

    def __init__(
        self,
        config: LLMConfig,
        batch_size: int = 1,
        seq_len: Optional[int] = None,
        dtype_bytes: int = 2,
        optimizer: str = "adamw"
    ):
        """Initialize memory estimator.

        Args:
            config: LLM configuration
            batch_size: Training batch size
            seq_len: Sequence length (defaults to config.max_seqlen)
            dtype_bytes: Bytes per parameter (2 for fp16/bf16, 4 for fp32)
            optimizer: Optimizer type (default "adamw")
        """
        self.config = config
        self.batch_size = batch_size
        self.seq_len = seq_len or config.max_seqlen
        self.dtype_bytes = dtype_bytes
        self.optimizer = optimizer

        self.counter = ParameterCounter(config)
        self.total_params = self.counter.count_total()["total"]

    def estimate_parameter_memory(self) -> dict:
        """Estimate model parameter memory."""
        params_bytes = self.total_params * self.dtype_bytes
        return {
            "params_bytes": params_bytes,
            "params_mb": params_bytes / (1024 ** 2)
        }

    def estimate_gradient_memory(self) -> dict:
        """Estimate gradient memory (same size as params in training dtype)."""
        grad_bytes = self.total_params * self.dtype_bytes
        return {
            "gradients_bytes": grad_bytes,
            "gradients_mb": grad_bytes / (1024 ** 2)
        }

    def estimate_optimizer_memory(self) -> dict:
        """Estimate optimizer state memory.

        AdamW stores 2 states (momentum, variance) in fp32.
        """
        if self.optimizer.lower() == "adamw":
            num_states = 2
            # Optimizer states typically in fp32
            state_bytes = self.total_params * 4 * num_states
            return {
                "states_bytes": state_bytes,
                "states_mb": state_bytes / (1024 ** 2),
                "num_states": num_states
            }
        else:
            # Default assumption
            num_states = 2
            state_bytes = self.total_params * 4 * num_states
            return {
                "states_bytes": state_bytes,
                "states_mb": state_bytes / (1024 ** 2),
                "num_states": num_states
            }

    def estimate_activation_memory(self) -> dict:
        """Estimate activation memory per layer and total.

        Returns rough estimate without activation checkpointing.
        """
        batch = self.batch_size
        seq = self.seq_len
        dim = self.config.dim
        n_heads = self.config.effective_n_heads
        ffn_dim = self.config.effective_ffn_dim
        n_layers = self.config.n_layers

        # Attention activations per layer:
        # Q, K, V, attn_output: 4 * batch * seq * dim
        attn_qkv = 4 * batch * seq * dim * self.dtype_bytes

        # Attention weights: batch * n_heads * seq * seq
        attn_weights = batch * n_heads * seq * seq * self.dtype_bytes

        # FFN activations per layer:
        # w1, w3 outputs + silu: 3 * batch * seq * ffn_dim
        ffn_activations = 3 * batch * seq * ffn_dim * self.dtype_bytes

        per_layer_bytes = attn_qkv + attn_weights + ffn_activations
        total_bytes = per_layer_bytes * n_layers

        return {
            "per_layer_bytes": per_layer_bytes,
            "per_layer_mb": per_layer_bytes / (1024 ** 2),
            "total_bytes": total_bytes,
            "total_mb": total_bytes / (1024 ** 2),
            "attn_mb": (attn_qkv + attn_weights) / (1024 ** 2),
            "ffn_mb": ffn_activations / (1024 ** 2)
        }

    def estimate_activation_memory_with_checkpointing(
        self,
        checkpoint_ratio: float = 1.0
    ) -> dict:
        """Estimate activation memory with gradient checkpointing.

        Args:
            checkpoint_ratio: Fraction of layers checkpointed (1.0 = all layers)

        Returns:
            Reduced activation memory estimate
        """
        base_act = self.estimate_activation_memory()
        n_layers = self.config.n_layers

        # With full checkpointing, we only store ~1 layer of activations
        # instead of n_layers
        checkpointed_layers = int(n_layers * checkpoint_ratio)
        saved_layers = max(0, checkpointed_layers - 1)

        per_layer = base_act["per_layer_bytes"]
        # Keep 1 layer active + non-checkpointed layers
        remaining_layers = n_layers - saved_layers
        total_bytes = per_layer * remaining_layers

        return {
            "total_bytes": total_bytes,
            "total_mb": total_bytes / (1024 ** 2),
            "saved_layers": saved_layers,
            "checkpoint_ratio": checkpoint_ratio,
            "memory_reduction": (base_act["total_bytes"] - total_bytes) / (1024 ** 2)
        }

    def estimate_total_memory(self, gradient_checkpointing: bool = False) -> dict:
        """Estimate total training memory."""
        params = self.estimate_parameter_memory()
        grads = self.estimate_gradient_memory()
        opt = self.estimate_optimizer_memory()

        if gradient_checkpointing:
            acts = self.estimate_activation_memory_with_checkpointing(1.0)
        else:
            acts = self.estimate_activation_memory()

        total_mb = params["params_mb"] + grads["gradients_mb"] + opt["states_mb"] + acts["total_mb"]

        return {
            "params_mb": params["params_mb"],
            "gradients_mb": grads["gradients_mb"],
            "optimizer_mb": opt["states_mb"],
            "activations_mb": acts["total_mb"],
            "total_mb": total_mb,
            "total_gb": total_mb / 1024,
            "gradient_checkpointing": gradient_checkpointing
        }

    def compare_dtypes(self) -> dict:
        """Compare memory for different dtypes."""
        dtypes = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1}
        comparison = {}

        for name, bytes_per in dtypes.items():
            original_dtype = self.dtype_bytes
            self.dtype_bytes = bytes_per

            total = self.estimate_total_memory(gradient_checkpointing=False)
            comparison[name] = {
                "total_mb": total["total_mb"],
                "total_gb": total["total_gb"],
                "bytes_per_param": bytes_per
            }

            self.dtype_bytes = original_dtype

        return comparison


class TrainingCostEstimator:
    """Estimate training time and cost."""

    def __init__(
        self,
        config: LLMConfig,
        total_tokens: int,
        batch_size: int = 1,
        seq_len: Optional[int] = None
    ):
        """Initialize cost estimator.

        Args:
            config: LLM configuration
            total_tokens: Total training tokens
            batch_size: Training batch size
            seq_len: Sequence length (defaults to config.max_seqlen)
        """
        self.config = config
        self.total_tokens = total_tokens
        self.batch_size = batch_size
        self.seq_len = seq_len or config.max_seqlen

        from lingua_enhanced.analysis import FLOPsEstimator
        self.flops_estimator = FLOPsEstimator(config)

    def estimate_total_flops(self) -> dict:
        """Estimate total FLOPs for entire training run."""
        flops_per_token = self.flops_estimator.estimate_forward_flops()["total_flops"]
        # Training: forward + backward (2x forward)
        flops_per_token *= 3

        tokens_per_step = self.batch_size * self.seq_len
        steps = self.total_tokens // tokens_per_step

        total_flops = steps * tokens_per_step * flops_per_token

        return {
            "total_flops": total_flops,
            "total_pflops": total_flops / 1e15,
            "steps": steps,
            "tokens_per_step": tokens_per_step,
            "flops_per_token": flops_per_token
        }

    def estimate_training_time(
        self,
        gpu_tflops: float = 300.0,
        mfu: float = 0.4,
        num_gpus: int = 1
    ) -> dict:
        """Estimate training wall-clock time.

        Args:
            gpu_tflops: GPU peak TFLOPS
            mfu: Model FLOPs Utilization (typical 0.3-0.5)
            num_gpus: Number of GPUs

        Returns:
            Time estimates
        """
        flops_info = self.estimate_total_flops()
        total_flops = flops_info["total_flops"]

        # Effective TFLOPS with MFU
        effective_tflops = gpu_tflops * mfu * num_gpus
        effective_flops_per_sec = effective_tflops * 1e12

        seconds = total_flops / effective_flops_per_sec
        hours = seconds / 3600
        days = hours / 24
        gpu_hours = hours * num_gpus

        return {
            "seconds": seconds,
            "hours": hours,
            "days": days,
            "gpu_hours": gpu_hours,
            "effective_tflops": effective_tflops,
            "mfu": mfu
        }

    def estimate_cost(
        self,
        gpu_hourly_rate: float = 2.0,
        gpu_tflops: float = 300.0,
        mfu: float = 0.4,
        num_gpus: int = 1
    ) -> dict:
        """Estimate monetary cost.

        Args:
            gpu_hourly_rate: Cost per GPU hour in USD
            gpu_tflops: GPU peak TFLOPS
            mfu: Model FLOPs Utilization
            num_gpus: Number of GPUs

        Returns:
            Cost estimates
        """
        time_info = self.estimate_training_time(gpu_tflops, mfu, num_gpus)
        gpu_hours = time_info["gpu_hours"]

        total_cost = gpu_hours * gpu_hourly_rate
        cost_per_billion = total_cost / (self.total_tokens / 1e9)

        return {
            "total_cost_usd": total_cost,
            "cost_per_billion_tokens": cost_per_billion,
            "gpu_hours": gpu_hours,
            "hourly_rate": gpu_hourly_rate
        }

    def chinchilla_comparison(self) -> dict:
        """Compare actual tokens vs Chinchilla optimal.

        Chinchilla: tokens ≈ 20 * params
        """
        counter = ParameterCounter(self.config)
        params = counter.count_total()["total"]

        optimal_tokens = 20 * params
        token_ratio = self.total_tokens / optimal_tokens

        if token_ratio < 0.5:
            rec = "Significantly under-trained by Chinchilla scaling laws"
        elif token_ratio < 0.9:
            rec = "Under-trained by Chinchilla scaling laws"
        elif token_ratio < 1.1:
            rec = "Near Chinchilla optimal"
        elif token_ratio < 2.0:
            rec = "Over-trained by Chinchilla scaling laws"
        else:
            rec = "Significantly over-trained by Chinchilla scaling laws"

        return {
            "actual_tokens": self.total_tokens,
            "optimal_tokens": int(optimal_tokens),
            "token_ratio": token_ratio,
            "recommendation": rec,
            "params": params
        }

    def generate_training_plan(
        self,
        num_gpus: int = 8,
        gpu_tflops: float = 300.0
    ) -> str:
        """Generate human-readable training plan."""
        flops_info = self.estimate_total_flops()
        time_info = self.estimate_training_time(gpu_tflops=gpu_tflops, num_gpus=num_gpus)
        cost_info = self.estimate_cost(gpu_tflops=gpu_tflops, num_gpus=num_gpus)
        chinchilla = self.chinchilla_comparison()

        mem_est = MemoryEstimator(self.config, self.batch_size, self.seq_len)
        mem = mem_est.estimate_total_memory()

        plan = f"""Training Plan for {self.config.dim}-dim model ({chinchilla['params']:,} params)
{'=' * 70}

Dataset:
  Total tokens: {self.total_tokens:,}
  Training steps: {flops_info['steps']:,}
  Tokens per step: {flops_info['tokens_per_step']:,}
  Batch size: {self.batch_size}
  Sequence length: {self.seq_len}

Compute:
  Total PFLOPs: {flops_info['total_pflops']:.2f}
  GPU count: {num_gpus}
  GPU TFLOPS: {gpu_tflops}
  Estimated MFU: {time_info['mfu']:.1%}

Time Estimate:
  Training time: {time_info['days']:.1f} days ({time_info['hours']:.1f} hours)
  GPU hours: {time_info['gpu_hours']:.1f}

Cost Estimate:
  Total cost: ${cost_info['total_cost_usd']:.2f}
  Cost per billion tokens: ${cost_info['cost_per_billion_tokens']:.2f}

Memory (per GPU):
  Parameters: {mem['params_mb']:.1f} MB
  Gradients: {mem['gradients_mb']:.1f} MB
  Optimizer: {mem['optimizer_mb']:.1f} MB
  Activations: {mem['activations_mb']:.1f} MB
  Total: {mem['total_gb']:.2f} GB

Chinchilla Analysis:
  {chinchilla['recommendation']}
  Optimal tokens: {chinchilla['optimal_tokens']:,}
  Actual/Optimal ratio: {chinchilla['token_ratio']:.2f}x
"""
        return plan


class HyperparameterAdvisor:
    """Suggest hyperparameters based on model size and resources."""

    def __init__(self, config: LLMConfig):
        """Initialize hyperparameter advisor.

        Args:
            config: LLM configuration
        """
        self.config = config
        counter = ParameterCounter(config)
        self.params = counter.count_total()["total"]

    def suggest_lr(self) -> dict:
        """Suggest learning rate based on model size.

        Common heuristic: smaller models use higher LR, scales down with size.
        """
        # Scale learning rate by sqrt(params) heuristic
        # Base: 3e-4 for ~100M params
        base_lr = 3e-4
        base_params = 100e6

        if self.params < base_params:
            # Smaller models can use higher LR
            suggested_lr = base_lr * math.sqrt(base_params / self.params)
            suggested_lr = min(suggested_lr, 1e-3)  # Cap at 1e-3
        else:
            # Larger models need lower LR
            suggested_lr = base_lr * math.sqrt(base_params / self.params)

        # Reasonable range
        lr_min = suggested_lr * 0.3
        lr_max = suggested_lr * 3.0

        if self.params < 10e6:
            reasoning = "Small model (<10M params): can use higher learning rate"
        elif self.params < 100e6:
            reasoning = "Medium model (10M-100M params): moderate learning rate"
        elif self.params < 1e9:
            reasoning = "Large model (100M-1B params): lower learning rate needed"
        else:
            reasoning = "Very large model (>1B params): very low learning rate required"

        return {
            "suggested_lr": suggested_lr,
            "range": (lr_min, lr_max),
            "reasoning": reasoning,
            "params": self.params
        }

    def suggest_batch_size(
        self,
        gpu_memory_gb: float = 80.0,
        dtype_bytes: int = 2
    ) -> dict:
        """Suggest batch size based on available memory.

        Args:
            gpu_memory_gb: Available GPU memory in GB
            dtype_bytes: Bytes per parameter (2 for fp16/bf16)

        Returns:
            Batch size suggestions
        """
        # Estimate memory for batch_size=1
        mem_est = MemoryEstimator(self.config, batch_size=1, dtype_bytes=dtype_bytes)
        base_mem = mem_est.estimate_total_memory(gradient_checkpointing=True)

        # Available memory for batching (leave 20% headroom)
        available_gb = gpu_memory_gb * 0.8

        # Activations scale roughly linearly with batch size
        fixed_mb = base_mem["params_mb"] + base_mem["gradients_mb"] + base_mem["optimizer_mb"]
        per_batch_mb = base_mem["activations_mb"]

        available_mb = available_gb * 1024
        available_for_batch_mb = available_mb - fixed_mb

        max_batch_size = int(available_for_batch_mb / per_batch_mb)
        max_batch_size = max(1, max_batch_size)

        # Suggest 70% of max for safety
        suggested_batch_size = max(1, int(max_batch_size * 0.7))

        # Estimate memory usage
        final_mem_est = MemoryEstimator(
            self.config,
            batch_size=suggested_batch_size,
            dtype_bytes=dtype_bytes
        )
        memory_usage = final_mem_est.estimate_total_memory(gradient_checkpointing=True)

        return {
            "max_batch_size": max_batch_size,
            "suggested_batch_size": suggested_batch_size,
            "memory_usage_gb": memory_usage["total_gb"],
            "available_gb": available_gb
        }

    def suggest_warmup(self, total_steps: int) -> dict:
        """Suggest warmup steps.

        Common practice: 1-5% of total steps, min 100, max 5000.
        """
        warmup_ratio = 0.02  # 2%
        warmup_steps = int(total_steps * warmup_ratio)

        # Clamp to reasonable range
        warmup_steps = max(100, min(warmup_steps, 5000))

        actual_ratio = warmup_steps / total_steps if total_steps > 0 else 0.0

        return {
            "warmup_steps": warmup_steps,
            "warmup_ratio": actual_ratio,
            "total_steps": total_steps
        }

    def suggest_training_config(
        self,
        total_tokens: int,
        num_gpus: int = 8,
        gpu_memory_gb: float = 80.0
    ) -> dict:
        """Generate full training configuration suggestion.

        Args:
            total_tokens: Total training tokens
            num_gpus: Number of GPUs
            gpu_memory_gb: GPU memory per device

        Returns:
            Complete training config
        """
        lr_info = self.suggest_lr()
        batch_info = self.suggest_batch_size(gpu_memory_gb=gpu_memory_gb)

        batch_size = batch_info["suggested_batch_size"]
        seq_len = self.config.max_seqlen
        tokens_per_step = batch_size * seq_len
        total_steps = total_tokens // tokens_per_step

        warmup_info = self.suggest_warmup(total_steps)

        return {
            "learning_rate": lr_info["suggested_lr"],
            "lr_range": lr_info["range"],
            "batch_size": batch_size,
            "max_batch_size": batch_info["max_batch_size"],
            "warmup_steps": warmup_info["warmup_steps"],
            "total_steps": total_steps,
            "scheduler": "cosine",
            "memory_usage_gb": batch_info["memory_usage_gb"],
            "params": self.params,
            "reasoning": {
                "lr": lr_info["reasoning"],
                "warmup_ratio": warmup_info["warmup_ratio"]
            }
        }
