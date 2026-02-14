"""Tests for architecture analysis module."""

import pytest
import math
from lingua_enhanced.analysis import (
    LLMConfig,
    ParameterCounter,
    FLOPsEstimator,
    ScalingLawAnalyzer,
    ArchitectureComparator
)


class TestLLMConfig:
    """Test LLMConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = LLMConfig()
        assert config.dim == 512
        assert config.n_layers == 8
        assert config.vocab_size == 32000
        assert config.max_seqlen == 1024
        assert config.tied_embeddings is False

    def test_effective_n_heads_explicit(self):
        """Test effective_n_heads with explicit n_heads."""
        config = LLMConfig(dim=512, n_heads=8)
        assert config.effective_n_heads == 8

    def test_effective_n_heads_from_head_dim(self):
        """Test effective_n_heads computed from head_dim."""
        config = LLMConfig(dim=512, head_dim=64)
        assert config.effective_n_heads == 8

    def test_effective_n_heads_fallback(self):
        """Test effective_n_heads fallback default."""
        config = LLMConfig(dim=512)
        assert config.effective_n_heads == 8

    def test_effective_head_dim_explicit(self):
        """Test effective_head_dim with explicit head_dim."""
        config = LLMConfig(dim=512, head_dim=64)
        assert config.effective_head_dim == 64

    def test_effective_head_dim_computed(self):
        """Test effective_head_dim computed from n_heads."""
        config = LLMConfig(dim=512, n_heads=8)
        assert config.effective_head_dim == 64

    def test_effective_n_kv_heads_explicit(self):
        """Test effective_n_kv_heads with GQA."""
        config = LLMConfig(dim=512, n_heads=8, n_kv_heads=2)
        assert config.effective_n_kv_heads == 2

    def test_effective_n_kv_heads_default(self):
        """Test effective_n_kv_heads defaults to n_heads."""
        config = LLMConfig(dim=512, n_heads=8)
        assert config.effective_n_kv_heads == 8

    def test_effective_ffn_dim_default(self):
        """Test FFN dimension calculation with defaults."""
        config = LLMConfig(dim=512, multiple_of=256)
        ffn_dim = config.effective_ffn_dim
        # 2 * 4 * 512 / 3 = 1365.33 -> round to multiple of 256 = 1536
        assert ffn_dim == 1536
        assert ffn_dim % config.multiple_of == 0

    def test_effective_ffn_dim_with_multiplier(self):
        """Test FFN dimension calculation with multiplier."""
        config = LLMConfig(dim=512, ffn_dim_multiplier=1.5, multiple_of=256)
        ffn_dim = config.effective_ffn_dim
        assert ffn_dim % config.multiple_of == 0
        # Should be larger than default
        default_config = LLMConfig(dim=512, multiple_of=256)
        assert ffn_dim > default_config.effective_ffn_dim


class TestParameterCounter:
    """Test ParameterCounter."""

    def test_count_embedding(self):
        """Test embedding parameter count."""
        config = LLMConfig(vocab_size=32000, dim=512)
        counter = ParameterCounter(config)
        assert counter.count_embedding() == 32000 * 512

    def test_count_attention_per_layer(self):
        """Test attention parameters per layer."""
        config = LLMConfig(dim=512, n_heads=8, head_dim=64)
        counter = ParameterCounter(config)
        attn = counter.count_attention_per_layer()

        # wq: 8 * 64 * 512 = 262144
        assert attn["wq"] == 8 * 64 * 512
        # wk, wv: same for non-GQA
        assert attn["wk"] == 8 * 64 * 512
        assert attn["wv"] == 8 * 64 * 512
        # wo: same
        assert attn["wo"] == 8 * 64 * 512
        assert attn["total"] == 4 * 8 * 64 * 512

    def test_count_attention_gqa(self):
        """Test attention parameters with GQA."""
        config = LLMConfig(dim=512, n_heads=8, head_dim=64, n_kv_heads=2)
        counter = ParameterCounter(config)
        attn = counter.count_attention_per_layer()

        # wq: 8 * 64 * 512
        assert attn["wq"] == 8 * 64 * 512
        # wk, wv: 2 * 64 * 512 (GQA)
        assert attn["wk"] == 2 * 64 * 512
        assert attn["wv"] == 2 * 64 * 512
        # wo: 8 * 64 * 512
        assert attn["wo"] == 8 * 64 * 512

    def test_count_ffn_per_layer(self):
        """Test FFN parameters per layer (SwiGLU)."""
        config = LLMConfig(dim=512)
        counter = ParameterCounter(config)
        ffn = counter.count_ffn_per_layer()

        ffn_dim = config.effective_ffn_dim
        # SwiGLU has 3 matrices
        assert ffn["w1"] == 512 * ffn_dim
        assert ffn["w2"] == ffn_dim * 512
        assert ffn["w3"] == 512 * ffn_dim
        assert ffn["total"] == 512 * ffn_dim * 2 + ffn_dim * 512

    def test_count_norm_per_layer(self):
        """Test norm parameters per layer."""
        config = LLMConfig(dim=512)
        counter = ParameterCounter(config)
        norm = counter.count_norm_per_layer()

        assert norm["attention_norm"] == 512
        assert norm["ffn_norm"] == 512
        assert norm["total"] == 1024

    def test_count_output_head_tied(self):
        """Test output head count with tied embeddings."""
        config = LLMConfig(vocab_size=32000, dim=512, tied_embeddings=True)
        counter = ParameterCounter(config)
        assert counter.count_output_head() == 0

    def test_count_output_head_untied(self):
        """Test output head count without tied embeddings."""
        config = LLMConfig(vocab_size=32000, dim=512, tied_embeddings=False)
        counter = ParameterCounter(config)
        assert counter.count_output_head() == 32000 * 512

    def test_count_total(self):
        """Test total parameter count."""
        config = LLMConfig(dim=512, n_layers=8, vocab_size=32000, tied_embeddings=False)
        counter = ParameterCounter(config)
        total = counter.count_total()

        assert total["embedding"] > 0
        assert total["per_layer_attn"] > 0
        assert total["per_layer_ffn"] > 0
        assert total["per_layer_norm"] > 0
        assert total["output_head"] > 0
        assert total["total"] > 0
        assert total["total_without_embedding"] == total["total"] - total["embedding"]

    def test_count_total_tied_embeddings(self):
        """Test total count with tied embeddings."""
        config = LLMConfig(tied_embeddings=True)
        counter = ParameterCounter(config)
        total = counter.count_total()

        assert total["output_head"] == 0
        assert total["total"] > 0

    def test_format_count_billions(self):
        """Test formatting billions."""
        config = LLMConfig()
        counter = ParameterCounter(config)
        assert counter.format_count(1_500_000_000) == "1.5B"

    def test_format_count_millions(self):
        """Test formatting millions."""
        config = LLMConfig()
        counter = ParameterCounter(config)
        assert counter.format_count(350_000_000) == "350.0M"

    def test_format_count_thousands(self):
        """Test formatting thousands."""
        config = LLMConfig()
        counter = ParameterCounter(config)
        assert counter.format_count(7_500) == "7.5K"

    def test_format_count_small(self):
        """Test formatting small numbers."""
        config = LLMConfig()
        counter = ParameterCounter(config)
        assert counter.format_count(512) == "512"


class TestFLOPsEstimator:
    """Test FLOPsEstimator."""

    def test_forward_flops_positive(self):
        """Test forward FLOPs are positive."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_forward_flops(seq_len=128, batch_size=1)

        assert flops["attention_flops"] > 0
        assert flops["ffn_flops"] > 0
        assert flops["per_layer_flops"] > 0
        assert flops["total_flops"] > 0

    def test_forward_flops_scaling_with_batch(self):
        """Test FLOPs scale linearly with batch size."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        flops_1 = estimator.estimate_forward_flops(seq_len=128, batch_size=1)
        flops_2 = estimator.estimate_forward_flops(seq_len=128, batch_size=2)

        assert flops_2["total_flops"] > flops_1["total_flops"]

    def test_forward_flops_scaling_with_seqlen(self):
        """Test FLOPs scale with sequence length."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        flops_128 = estimator.estimate_forward_flops(seq_len=128, batch_size=1)
        flops_256 = estimator.estimate_forward_flops(seq_len=256, batch_size=1)

        assert flops_256["total_flops"] > flops_128["total_flops"]

    def test_forward_flops_default_seqlen(self):
        """Test forward FLOPs with default sequence length."""
        config = LLMConfig(dim=512, n_layers=8, max_seqlen=1024)
        estimator = FLOPsEstimator(config)
        flops = estimator.estimate_forward_flops()

        assert flops["total_flops"] > 0

    def test_backward_flops_approximately_2x_forward(self):
        """Test backward FLOPs ≈ 2x forward."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        forward = estimator.estimate_forward_flops(seq_len=128)
        backward = estimator.estimate_backward_flops(seq_len=128)

        assert backward["total_flops"] == forward["total_flops"] * 2

    def test_step_flops(self):
        """Test training step FLOPs (forward + backward)."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        forward = estimator.estimate_forward_flops(seq_len=128)
        backward = estimator.estimate_backward_flops(seq_len=128)
        step = estimator.estimate_step_flops(seq_len=128)

        assert step["forward_flops"] == forward["total_flops"]
        assert step["backward_flops"] == backward["total_flops"]
        assert step["total_flops"] == forward["total_flops"] + backward["total_flops"]

    def test_flops_per_token_approximation(self):
        """Test FLOPs per token ≈ 6 * params."""
        config = LLMConfig(dim=512, n_layers=8)
        estimator = FLOPsEstimator(config)
        counter = ParameterCounter(config)

        flops_per_token = estimator.flops_per_token()
        total_params = counter.count_total()["total"]

        assert flops_per_token == 6 * total_params


class TestScalingLawAnalyzer:
    """Test ScalingLawAnalyzer."""

    def test_chinchilla_optimal_tokens(self):
        """Test Chinchilla optimal tokens calculation."""
        analyzer = ScalingLawAnalyzer()
        params = 1_000_000_000  # 1B params
        optimal_tokens = analyzer.chinchilla_optimal_tokens(params)

        assert optimal_tokens == 20_000_000_000  # 20B tokens

    def test_chinchilla_optimal_params(self):
        """Test optimal params from compute budget."""
        analyzer = ScalingLawAnalyzer()
        compute_budget = 1.2e21  # Some compute budget

        result = analyzer.chinchilla_optimal_params(compute_budget)

        assert result["optimal_params"] > 0
        assert result["optimal_tokens"] > 0
        assert result["compute_budget"] == compute_budget
        # Check relationship: tokens ≈ 20 * params
        assert abs(result["optimal_tokens"] - 20 * result["optimal_params"]) < result["optimal_params"]

    def test_estimate_loss_positive(self):
        """Test loss estimation returns positive value."""
        analyzer = ScalingLawAnalyzer()
        loss = analyzer.estimate_loss(params=1_000_000_000, tokens=20_000_000_000)

        assert loss > 0

    def test_estimate_loss_scaling(self):
        """Test loss decreases with more params/tokens."""
        analyzer = ScalingLawAnalyzer()
        loss_small = analyzer.estimate_loss(params=100_000_000, tokens=1_000_000_000)
        loss_large = analyzer.estimate_loss(params=1_000_000_000, tokens=20_000_000_000)

        assert loss_large < loss_small

    def test_compute_efficiency(self):
        """Test compute efficiency calculation."""
        analyzer = ScalingLawAnalyzer()
        config = LLMConfig(dim=512, n_layers=8)
        tokens_trained = 1_000_000
        compute_used = 1e15

        efficiency = analyzer.compute_efficiency(config, tokens_trained, compute_used)

        assert "mfu" in efficiency
        assert "tokens_per_flop" in efficiency
        assert efficiency["mfu"] >= 0
        assert efficiency["tokens_per_flop"] >= 0

    def test_compute_efficiency_zero_compute(self):
        """Test compute efficiency with zero compute."""
        analyzer = ScalingLawAnalyzer()
        config = LLMConfig(dim=512, n_layers=8)

        efficiency = analyzer.compute_efficiency(config, tokens_trained=1000, compute_used=0)

        assert efficiency["mfu"] == 0.0
        assert efficiency["tokens_per_flop"] == 0.0

    def test_recommend_config_small(self):
        """Test config recommendation for small model."""
        analyzer = ScalingLawAnalyzer()
        config = analyzer.recommend_config(target_params=50_000_000)

        assert config.dim > 0
        assert config.n_layers > 0
        assert config.effective_n_heads > 0

    def test_recommend_config_medium(self):
        """Test config recommendation for medium model."""
        analyzer = ScalingLawAnalyzer()
        config = analyzer.recommend_config(target_params=500_000_000)

        assert config.dim >= 1024
        assert config.n_layers > 0

    def test_recommend_config_large(self):
        """Test config recommendation for large model."""
        analyzer = ScalingLawAnalyzer()
        config = analyzer.recommend_config(target_params=7_000_000_000)

        assert config.dim >= 4096
        assert config.n_layers > 0

    def test_recommend_config_scaling(self):
        """Test recommended configs scale with target params."""
        analyzer = ScalingLawAnalyzer()
        config_small = analyzer.recommend_config(target_params=100_000_000)
        config_large = analyzer.recommend_config(target_params=10_000_000_000)

        assert config_large.dim > config_small.dim
        assert config_large.n_layers > config_small.n_layers


class TestArchitectureComparator:
    """Test ArchitectureComparator."""

    def test_register(self):
        """Test registering configurations."""
        comparator = ArchitectureComparator()
        config = LLMConfig(dim=512, n_layers=8)

        comparator.register("test_model", config)
        assert "test_model" in comparator.configs

    def test_compare_single(self):
        """Test comparison with single config."""
        comparator = ArchitectureComparator()
        config = LLMConfig(dim=512, n_layers=8)
        comparator.register("model_a", config)

        comparison = comparator.compare()

        assert "model_a" in comparison
        assert comparison["model_a"]["total_params"] > 0
        assert "total_params_formatted" in comparison["model_a"]
        assert "forward_flops" in comparison["model_a"]
        assert "config" in comparison["model_a"]

    def test_compare_multiple(self):
        """Test comparison with multiple configs."""
        comparator = ArchitectureComparator()
        config_small = LLMConfig(dim=512, n_layers=8)
        config_large = LLMConfig(dim=1024, n_layers=16)

        comparator.register("small", config_small)
        comparator.register("large", config_large)

        comparison = comparator.compare()

        assert len(comparison) == 2
        assert comparison["large"]["total_params"] > comparison["small"]["total_params"]

    def test_compare_attention_ffn_ratio(self):
        """Test attention/FFN ratio calculation."""
        comparator = ArchitectureComparator()
        config = LLMConfig(dim=512, n_layers=8)
        comparator.register("test", config)

        comparison = comparator.compare()

        assert "attention_ratio" in comparison["test"]
        assert "ffn_ratio" in comparison["test"]
        # Ratios should sum to 1.0
        assert abs(comparison["test"]["attention_ratio"] + comparison["test"]["ffn_ratio"] - 1.0) < 0.01

    def test_generate_report_empty(self):
        """Test report generation with no configs."""
        comparator = ArchitectureComparator()
        report = comparator.generate_report()

        assert "No configurations" in report

    def test_generate_report_single(self):
        """Test report generation with single config."""
        comparator = ArchitectureComparator()
        config = LLMConfig(dim=512, n_layers=8)
        comparator.register("model_a", config)

        report = comparator.generate_report()

        assert "model_a" in report
        assert "Params" in report
        assert "Dim" in report
        assert "Layers" in report

    def test_generate_report_multiple(self):
        """Test report generation with multiple configs."""
        comparator = ArchitectureComparator()
        config_small = LLMConfig(dim=512, n_layers=8)
        config_large = LLMConfig(dim=1024, n_layers=16)

        comparator.register("small", config_small)
        comparator.register("large", config_large)

        report = comparator.generate_report()

        assert "small" in report
        assert "large" in report
        assert report.count("\n") >= 4  # header + separator + 2 rows + separator


class TestCrossValidation:
    """Cross-validation tests."""

    def test_small_vs_large_params(self):
        """Test small config has fewer params than large."""
        small = LLMConfig(dim=512, n_layers=8)
        large = LLMConfig(dim=2048, n_layers=24)

        counter_small = ParameterCounter(small)
        counter_large = ParameterCounter(large)

        assert counter_large.count_total()["total"] > counter_small.count_total()["total"]

    def test_small_vs_large_flops(self):
        """Test small config has fewer FLOPs than large."""
        small = LLMConfig(dim=512, n_layers=8)
        large = LLMConfig(dim=2048, n_layers=24)

        estimator_small = FLOPsEstimator(small)
        estimator_large = FLOPsEstimator(large)

        flops_small = estimator_small.estimate_forward_flops(seq_len=128)
        flops_large = estimator_large.estimate_forward_flops(seq_len=128)

        assert flops_large["total_flops"] > flops_small["total_flops"]

    def test_gqa_reduces_kv_params(self):
        """Test GQA reduces KV parameters."""
        normal = LLMConfig(dim=512, n_heads=8, n_kv_heads=8)
        gqa = LLMConfig(dim=512, n_heads=8, n_kv_heads=2)

        counter_normal = ParameterCounter(normal)
        counter_gqa = ParameterCounter(gqa)

        attn_normal = counter_normal.count_attention_per_layer()
        attn_gqa = counter_gqa.count_attention_per_layer()

        assert attn_gqa["total"] < attn_normal["total"]

    def test_single_layer_model(self):
        """Test single layer model works correctly."""
        config = LLMConfig(dim=512, n_layers=1)
        counter = ParameterCounter(config)
        total = counter.count_total()

        assert total["total"] > 0
        per_layer = total["per_layer_attn"] + total["per_layer_ffn"] + total["per_layer_norm"]
        assert total["total"] == total["embedding"] + per_layer + total["output_head"]
