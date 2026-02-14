"""Tests for training estimation module."""

import pytest
import math
from lingua_enhanced.analysis import LLMConfig
from lingua_enhanced.training import (
    LRScheduleSimulator,
    MemoryEstimator,
    TrainingCostEstimator,
    HyperparameterAdvisor
)


# Test fixtures
@pytest.fixture
def small_config():
    """Small test config."""
    return LLMConfig(
        dim=256,
        n_layers=4,
        n_heads=4,
        vocab_size=1000,
        max_seqlen=128
    )


@pytest.fixture
def medium_config():
    """Medium test config."""
    return LLMConfig(
        dim=512,
        n_layers=8,
        n_heads=8,
        vocab_size=5000,
        max_seqlen=512
    )


@pytest.fixture
def large_config():
    """Large test config."""
    return LLMConfig(
        dim=2048,
        n_layers=24,
        n_heads=16,
        vocab_size=50000,
        max_seqlen=2048
    )


# LRScheduleSimulator tests
class TestLRScheduleSimulator:
    """Test LR schedule simulation."""

    def test_constant_scheduler(self):
        """Test constant LR schedule."""
        sim = LRScheduleSimulator(
            scheduler="constant",
            warmup=100,
            n_steps=1000,
            lr=3e-4
        )

        # During warmup
        assert sim.get_lr(0) < sim.lr
        assert sim.get_lr(50) < sim.lr
        assert abs(sim.get_lr(99) - sim.lr) < 1e-6

        # After warmup - constant
        assert abs(sim.get_lr(100) - sim.lr) < 1e-10
        assert abs(sim.get_lr(500) - sim.lr) < 1e-10
        assert abs(sim.get_lr(999) - sim.lr) < 1e-10

    def test_linear_scheduler(self):
        """Test linear decay schedule."""
        sim = LRScheduleSimulator(
            scheduler="linear",
            warmup=100,
            n_steps=1000,
            lr=3e-4,
            min_ratio=0.1
        )

        # Warmup increases
        assert sim.get_lr(0) < sim.get_lr(50)
        assert sim.get_lr(50) < sim.get_lr(99)

        # Post-warmup decay
        lr_100 = sim.get_lr(100)
        lr_500 = sim.get_lr(500)
        lr_999 = sim.get_lr(999)

        assert lr_100 > lr_500
        assert lr_500 > lr_999

        # Final LR near min_ratio
        expected_min = sim.lr * sim.min_ratio
        assert abs(lr_999 - expected_min) < 1e-5

    def test_inv_sqrt_scheduler(self):
        """Test inverse sqrt schedule."""
        sim = LRScheduleSimulator(
            scheduler="inv_sqrt",
            warmup=100,
            n_steps=1000,
            lr=3e-4
        )

        # Warmup increases
        assert sim.get_lr(0) < sim.get_lr(50)

        # Post-warmup follows inverse sqrt
        lr_100 = sim.get_lr(100)
        lr_400 = sim.get_lr(400)

        # At step 400, LR should be ~sqrt(100/400) = 0.5x of step 100
        ratio = lr_400 / lr_100
        expected_ratio = math.sqrt(100 / 400)
        assert abs(ratio - expected_ratio) < 0.1

    def test_cosine_scheduler(self):
        """Test cosine annealing schedule."""
        sim = LRScheduleSimulator(
            scheduler="cosine",
            warmup=100,
            n_steps=1000,
            lr=3e-4,
            min_ratio=0.1,
            cycle_length=1.0,
            cosine_theta=1.0
        )

        # Warmup increases
        assert sim.get_lr(0) < sim.get_lr(99)

        # Post-warmup cosine decay
        lr_100 = sim.get_lr(100)
        lr_550 = sim.get_lr(550)  # Middle of decay
        lr_999 = sim.get_lr(999)

        # Should decay smoothly
        assert lr_100 > lr_550
        assert lr_550 > lr_999

        # Final LR near min_ratio
        expected_min = sim.lr * sim.min_ratio
        assert abs(lr_999 - expected_min) < sim.lr * 0.05

    def test_wsd_scheduler(self):
        """Test warmup-stable-decay schedule."""
        sim = LRScheduleSimulator(
            scheduler="wsd",
            warmup=100,
            n_steps=1000,
            lr=3e-4,
            decay_fraction=0.1,
            exp_factor=0.5
        )

        # Warmup increases
        assert sim.get_lr(0) < sim.get_lr(99)

        # Stable phase (90% of training)
        stable_end = int(1000 * 0.9)
        lr_100 = sim.get_lr(100)
        lr_500 = sim.get_lr(500)
        lr_stable = sim.get_lr(stable_end - 1)

        # All stable phase LRs should be peak
        assert abs(lr_100 - sim.lr) < 1e-10
        assert abs(lr_500 - sim.lr) < 1e-10
        assert abs(lr_stable - sim.lr) < 1e-10

        # Decay phase
        lr_950 = sim.get_lr(950)
        lr_999 = sim.get_lr(999)
        assert lr_950 < sim.lr
        assert lr_999 < lr_950

    def test_warmup_phase_all_schedulers(self):
        """Test that all schedulers increase during warmup."""
        schedulers = ["constant", "linear", "inv_sqrt", "cosine", "wsd"]

        for sched in schedulers:
            sim = LRScheduleSimulator(
                scheduler=sched,
                warmup=100,
                n_steps=1000,
                lr=3e-4
            )

            lr_0 = sim.get_lr(0)
            lr_50 = sim.get_lr(50)
            lr_99 = sim.get_lr(99)

            assert lr_0 < lr_50, f"{sched} warmup failed at step 0->50"
            assert lr_50 < lr_99, f"{sched} warmup failed at step 50->99"

    def test_generate_schedule(self):
        """Test schedule generation."""
        sim = LRScheduleSimulator(
            scheduler="linear",
            warmup=100,
            n_steps=1000,
            lr=3e-4
        )

        schedule = sim.generate_schedule(num_points=20)

        assert len(schedule) == 20
        assert all("step" in p and "lr" in p and "lr_ratio" in p for p in schedule)
        assert schedule[0]["step"] == 0
        assert schedule[-1]["step"] == 999

        # LR ratio should be <= 1.0
        assert all(p["lr_ratio"] <= 1.0 for p in schedule)

    def test_find_lr_at_fraction(self):
        """Test finding LR at specific fraction."""
        sim = LRScheduleSimulator(
            scheduler="linear",
            warmup=100,
            n_steps=1000,
            lr=3e-4
        )

        lr_start = sim.find_lr_at_fraction(0.0)
        lr_mid = sim.find_lr_at_fraction(0.5)
        lr_end = sim.find_lr_at_fraction(1.0)

        assert lr_start < lr_mid  # Still in warmup/early decay
        assert lr_mid > lr_end  # Decay

    def test_compare_schedules(self):
        """Test scheduler comparison."""
        schedulers = ["constant", "linear", "cosine"]
        comparison = LRScheduleSimulator.compare_schedules(
            schedulers=schedulers,
            n_steps=1000,
            warmup=100,
            lr=3e-4
        )

        assert len(comparison) == 3
        for sched in schedulers:
            assert sched in comparison
            assert "schedule" in comparison[sched]
            assert "peak_lr" in comparison[sched]
            assert "final_lr" in comparison[sched]
            assert "avg_lr" in comparison[sched]

        # Constant should have highest avg LR
        assert comparison["constant"]["avg_lr"] >= comparison["linear"]["avg_lr"]

    def test_invalid_scheduler_raises(self):
        """Test invalid scheduler name raises error."""
        with pytest.raises(ValueError):
            LRScheduleSimulator(
                scheduler="invalid",
                warmup=100,
                n_steps=1000
            )

    def test_zero_warmup(self):
        """Test scheduler with zero warmup."""
        sim = LRScheduleSimulator(
            scheduler="linear",
            warmup=0,
            n_steps=1000,
            lr=3e-4
        )

        # Should start at peak LR
        assert abs(sim.get_lr(0) - sim.lr) < 1e-10

    def test_negative_step_returns_zero(self):
        """Test negative step returns 0."""
        sim = LRScheduleSimulator(
            scheduler="constant",
            warmup=100,
            n_steps=1000,
            lr=3e-4
        )

        assert sim.get_lr(-1) == 0.0
        assert sim.get_lr(-100) == 0.0


# MemoryEstimator tests
class TestMemoryEstimator:
    """Test memory estimation."""

    def test_parameter_memory_positive(self, small_config):
        """Test parameter memory is positive."""
        est = MemoryEstimator(small_config)
        mem = est.estimate_parameter_memory()

        assert mem["params_bytes"] > 0
        assert mem["params_mb"] > 0

    def test_gradient_equals_param_size(self, small_config):
        """Test gradient memory equals param size."""
        est = MemoryEstimator(small_config, dtype_bytes=2)
        params = est.estimate_parameter_memory()
        grads = est.estimate_gradient_memory()

        assert params["params_bytes"] == grads["gradients_bytes"]
        assert abs(params["params_mb"] - grads["gradients_mb"]) < 1e-6

    def test_optimizer_memory(self, small_config):
        """Test optimizer state memory (2x params in fp32)."""
        est = MemoryEstimator(small_config, dtype_bytes=2, optimizer="adamw")
        opt = est.estimate_optimizer_memory()

        assert opt["num_states"] == 2
        assert opt["states_bytes"] > 0

        # Optimizer should be larger than params (fp32 vs fp16)
        params = est.estimate_parameter_memory()
        assert opt["states_bytes"] > params["params_bytes"]

    def test_activation_memory_positive(self, small_config):
        """Test activation memory is positive."""
        est = MemoryEstimator(small_config, batch_size=4)
        act = est.estimate_activation_memory()

        assert act["total_bytes"] > 0
        assert act["per_layer_bytes"] > 0
        assert act["total_mb"] > 0
        assert act["attn_mb"] > 0
        assert act["ffn_mb"] > 0

    def test_activation_scales_with_batch(self, small_config):
        """Test activation memory scales with batch size."""
        est1 = MemoryEstimator(small_config, batch_size=1)
        est2 = MemoryEstimator(small_config, batch_size=4)

        act1 = est1.estimate_activation_memory()
        act2 = est2.estimate_activation_memory()

        # Should be ~4x with 4x batch
        ratio = act2["total_bytes"] / act1["total_bytes"]
        assert 3.5 < ratio < 4.5

    def test_checkpointing_reduces_memory(self, small_config):
        """Test gradient checkpointing reduces memory."""
        est = MemoryEstimator(small_config, batch_size=4)
        act_full = est.estimate_activation_memory()
        act_checkpoint = est.estimate_activation_memory_with_checkpointing(1.0)

        assert act_checkpoint["total_bytes"] < act_full["total_bytes"]
        assert act_checkpoint["memory_reduction"] > 0
        assert act_checkpoint["saved_layers"] > 0

    def test_total_memory(self, small_config):
        """Test total memory estimation."""
        est = MemoryEstimator(small_config)
        mem = est.estimate_total_memory()

        assert mem["params_mb"] > 0
        assert mem["gradients_mb"] > 0
        assert mem["optimizer_mb"] > 0
        assert mem["activations_mb"] > 0
        assert mem["total_mb"] > 0
        assert mem["total_gb"] > 0

        # Total should sum components
        total = (mem["params_mb"] + mem["gradients_mb"] +
                 mem["optimizer_mb"] + mem["activations_mb"])
        assert abs(mem["total_mb"] - total) < 1e-6

    def test_total_memory_with_checkpointing(self, small_config):
        """Test total memory with checkpointing."""
        est = MemoryEstimator(small_config)
        mem_full = est.estimate_total_memory(gradient_checkpointing=False)
        mem_checkpoint = est.estimate_total_memory(gradient_checkpointing=True)

        assert mem_checkpoint["total_mb"] < mem_full["total_mb"]
        assert mem_checkpoint["gradient_checkpointing"] is True
        assert mem_full["gradient_checkpointing"] is False

    def test_compare_dtypes(self, small_config):
        """Test dtype comparison."""
        est = MemoryEstimator(small_config, dtype_bytes=2)
        comparison = est.compare_dtypes()

        assert "fp32" in comparison
        assert "fp16" in comparison
        assert "bf16" in comparison
        assert "fp8" in comparison

        # fp32 > fp16 > fp8
        assert comparison["fp32"]["total_mb"] > comparison["fp16"]["total_mb"]
        assert comparison["fp16"]["total_mb"] > comparison["fp8"]["total_mb"]

        # bf16 should equal fp16
        assert abs(comparison["bf16"]["total_mb"] - comparison["fp16"]["total_mb"]) < 1e-6

    def test_larger_model_more_memory(self, small_config, large_config):
        """Test larger model uses more memory."""
        est_small = MemoryEstimator(small_config)
        est_large = MemoryEstimator(large_config)

        mem_small = est_small.estimate_total_memory()
        mem_large = est_large.estimate_total_memory()

        assert mem_large["total_mb"] > mem_small["total_mb"]

    def test_single_layer_model(self):
        """Test memory estimation for single layer."""
        config = LLMConfig(dim=256, n_layers=1, n_heads=4, vocab_size=1000, max_seqlen=128)
        est = MemoryEstimator(config)
        mem = est.estimate_total_memory()

        assert mem["total_mb"] > 0

    def test_tiny_batch_size(self, small_config):
        """Test with batch size 1."""
        est = MemoryEstimator(small_config, batch_size=1)
        mem = est.estimate_total_memory()

        assert mem["total_mb"] > 0
        assert mem["activations_mb"] > 0


# TrainingCostEstimator tests
class TestTrainingCostEstimator:
    """Test training cost estimation."""

    def test_total_flops_positive(self, small_config):
        """Test total FLOPs estimation."""
        est = TrainingCostEstimator(small_config, total_tokens=1_000_000, batch_size=4)
        flops = est.estimate_total_flops()

        assert flops["total_flops"] > 0
        assert flops["total_pflops"] > 0
        assert flops["steps"] > 0
        assert flops["tokens_per_step"] == 4 * small_config.max_seqlen

    def test_training_time_positive(self, small_config):
        """Test training time estimation."""
        est = TrainingCostEstimator(small_config, total_tokens=1_000_000)
        time = est.estimate_training_time(gpu_tflops=300.0, mfu=0.4, num_gpus=8)

        assert time["seconds"] > 0
        assert time["hours"] > 0
        assert time["days"] > 0
        assert time["gpu_hours"] > 0
        assert time["effective_tflops"] > 0
        assert time["mfu"] == 0.4

    def test_cost_positive(self, small_config):
        """Test cost estimation."""
        est = TrainingCostEstimator(small_config, total_tokens=1_000_000)
        cost = est.estimate_cost(gpu_hourly_rate=2.0, num_gpus=8)

        assert cost["total_cost_usd"] > 0
        assert cost["cost_per_billion_tokens"] > 0
        assert cost["gpu_hours"] > 0

    def test_more_gpus_faster_cheaper_per_gpu(self, small_config):
        """Test more GPUs reduce time proportionally."""
        est = TrainingCostEstimator(small_config, total_tokens=1_000_000)

        time_1gpu = est.estimate_training_time(num_gpus=1)
        time_8gpu = est.estimate_training_time(num_gpus=8)

        # 8 GPUs should be ~8x faster
        ratio = time_1gpu["hours"] / time_8gpu["hours"]
        assert 7.0 < ratio < 9.0

    def test_chinchilla_comparison(self, small_config):
        """Test Chinchilla optimal token comparison."""
        est = TrainingCostEstimator(small_config, total_tokens=10_000_000)
        chinchilla = est.chinchilla_comparison()

        assert "actual_tokens" in chinchilla
        assert "optimal_tokens" in chinchilla
        assert "token_ratio" in chinchilla
        assert "recommendation" in chinchilla
        assert "params" in chinchilla

        assert chinchilla["actual_tokens"] == 10_000_000
        assert chinchilla["optimal_tokens"] > 0
        assert chinchilla["token_ratio"] > 0

    def test_chinchilla_undertrained(self, large_config):
        """Test Chinchilla detects under-training."""
        # Large model, few tokens = under-trained
        est = TrainingCostEstimator(large_config, total_tokens=1_000_000)
        chinchilla = est.chinchilla_comparison()

        assert chinchilla["token_ratio"] < 1.0
        assert "under-trained" in chinchilla["recommendation"].lower()

    def test_chinchilla_overtrained(self, small_config):
        """Test Chinchilla detects over-training."""
        # Small model, many tokens = over-trained
        est = TrainingCostEstimator(small_config, total_tokens=100_000_000)
        chinchilla = est.chinchilla_comparison()

        assert chinchilla["token_ratio"] > 1.0
        assert "over-trained" in chinchilla["recommendation"].lower()

    def test_generate_training_plan(self, small_config):
        """Test training plan generation."""
        est = TrainingCostEstimator(small_config, total_tokens=10_000_000)
        plan = est.generate_training_plan(num_gpus=8)

        assert isinstance(plan, str)
        assert len(plan) > 0
        assert "Training Plan" in plan
        assert "Dataset:" in plan
        assert "Compute:" in plan
        assert "Time Estimate:" in plan
        assert "Cost Estimate:" in plan
        assert "Chinchilla Analysis:" in plan


# HyperparameterAdvisor tests
class TestHyperparameterAdvisor:
    """Test hyperparameter suggestions."""

    def test_suggest_lr(self, small_config):
        """Test LR suggestion."""
        advisor = HyperparameterAdvisor(small_config)
        lr_info = advisor.suggest_lr()

        assert "suggested_lr" in lr_info
        assert "range" in lr_info
        assert "reasoning" in lr_info
        assert "params" in lr_info

        assert lr_info["suggested_lr"] > 0
        assert len(lr_info["range"]) == 2
        assert lr_info["range"][0] < lr_info["suggested_lr"] < lr_info["range"][1]

    def test_larger_model_lower_lr(self, small_config, large_config):
        """Test larger models get lower LR suggestions."""
        advisor_small = HyperparameterAdvisor(small_config)
        advisor_large = HyperparameterAdvisor(large_config)

        lr_small = advisor_small.suggest_lr()
        lr_large = advisor_large.suggest_lr()

        assert lr_small["suggested_lr"] > lr_large["suggested_lr"]

    def test_suggest_batch_size(self, small_config):
        """Test batch size suggestion."""
        advisor = HyperparameterAdvisor(small_config)
        batch_info = advisor.suggest_batch_size(gpu_memory_gb=80.0)

        assert "max_batch_size" in batch_info
        assert "suggested_batch_size" in batch_info
        assert "memory_usage_gb" in batch_info

        assert batch_info["max_batch_size"] > 0
        assert batch_info["suggested_batch_size"] > 0
        assert batch_info["suggested_batch_size"] <= batch_info["max_batch_size"]
        assert batch_info["memory_usage_gb"] > 0

    def test_more_memory_larger_batch(self, small_config):
        """Test more GPU memory allows larger batch."""
        advisor = HyperparameterAdvisor(small_config)

        batch_40gb = advisor.suggest_batch_size(gpu_memory_gb=40.0)
        batch_80gb = advisor.suggest_batch_size(gpu_memory_gb=80.0)

        assert batch_80gb["suggested_batch_size"] > batch_40gb["suggested_batch_size"]

    def test_suggest_warmup(self, small_config):
        """Test warmup suggestion."""
        advisor = HyperparameterAdvisor(small_config)
        warmup = advisor.suggest_warmup(total_steps=10000)

        assert "warmup_steps" in warmup
        assert "warmup_ratio" in warmup
        assert "total_steps" in warmup

        assert warmup["warmup_steps"] > 0
        assert 0.0 < warmup["warmup_ratio"] < 0.1
        assert warmup["total_steps"] == 10000

    def test_warmup_clamped(self, small_config):
        """Test warmup is clamped to reasonable range."""
        advisor = HyperparameterAdvisor(small_config)

        # Very few steps - should get min warmup
        warmup_short = advisor.suggest_warmup(total_steps=500)
        assert warmup_short["warmup_steps"] >= 100

        # Many steps - should get max warmup
        warmup_long = advisor.suggest_warmup(total_steps=1_000_000)
        assert warmup_long["warmup_steps"] <= 5000

    def test_suggest_training_config(self, small_config):
        """Test full training config suggestion."""
        advisor = HyperparameterAdvisor(small_config)
        config = advisor.suggest_training_config(
            total_tokens=10_000_000,
            num_gpus=8,
            gpu_memory_gb=80.0
        )

        assert "learning_rate" in config
        assert "lr_range" in config
        assert "batch_size" in config
        assert "max_batch_size" in config
        assert "warmup_steps" in config
        assert "total_steps" in config
        assert "scheduler" in config
        assert "memory_usage_gb" in config
        assert "params" in config
        assert "reasoning" in config

        assert config["learning_rate"] > 0
        assert config["batch_size"] > 0
        assert config["warmup_steps"] > 0
        assert config["total_steps"] > 0


# Integration tests
class TestIntegration:
    """Integration tests across components."""

    def test_full_training_workflow(self, medium_config):
        """Test complete training estimation workflow."""
        # Setup
        total_tokens = 50_000_000
        batch_size = 16
        num_gpus = 8

        # Memory estimation
        mem_est = MemoryEstimator(medium_config, batch_size=batch_size)
        memory = mem_est.estimate_total_memory(gradient_checkpointing=True)
        assert memory["total_gb"] < 80.0  # Fits on H100

        # Cost estimation
        cost_est = TrainingCostEstimator(
            medium_config,
            total_tokens=total_tokens,
            batch_size=batch_size
        )
        flops = cost_est.estimate_total_flops()
        time = cost_est.estimate_training_time(num_gpus=num_gpus)
        cost = cost_est.estimate_cost(num_gpus=num_gpus)

        assert flops["total_pflops"] > 0
        assert time["days"] > 0
        assert cost["total_cost_usd"] > 0

        # Hyperparameter suggestions
        advisor = HyperparameterAdvisor(medium_config)
        config = advisor.suggest_training_config(
            total_tokens=total_tokens,
            num_gpus=num_gpus
        )

        assert config["batch_size"] > 0
        assert config["learning_rate"] > 0

        # LR schedule
        sim = LRScheduleSimulator(
            scheduler="cosine",
            warmup=config["warmup_steps"],
            n_steps=config["total_steps"],
            lr=config["learning_rate"]
        )
        schedule = sim.generate_schedule()
        assert len(schedule) > 0

    def test_fp16_vs_fp32_memory_savings(self, medium_config):
        """Test fp16 saves memory vs fp32."""
        est_fp32 = MemoryEstimator(medium_config, dtype_bytes=4)
        est_fp16 = MemoryEstimator(medium_config, dtype_bytes=2)

        mem_fp32 = est_fp32.estimate_total_memory()
        mem_fp16 = est_fp16.estimate_total_memory()

        # fp16 should use significantly less memory
        assert mem_fp16["total_mb"] < mem_fp32["total_mb"]
        ratio = mem_fp16["total_mb"] / mem_fp32["total_mb"]
        assert 0.4 < ratio < 0.7  # Not exactly 0.5 due to fp32 optimizer states

    def test_checkpointing_memory_reduction(self, large_config):
        """Test checkpointing reduces memory significantly."""
        est = MemoryEstimator(large_config, batch_size=8)

        mem_no_cp = est.estimate_total_memory(gradient_checkpointing=False)
        mem_cp = est.estimate_total_memory(gradient_checkpointing=True)

        reduction_ratio = mem_cp["total_mb"] / mem_no_cp["total_mb"]
        assert reduction_ratio < 0.8  # At least 20% reduction
