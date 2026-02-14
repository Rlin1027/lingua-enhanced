"""Tests for config library module."""

import pytest
import math
from lingua_enhanced.analysis import LLMConfig, ParameterCounter
from lingua_enhanced.configs import (
    ModelZoo,
    ConfigBuilder,
    ConfigComparator,
    ScalingConfigGenerator
)


class TestModelZoo:
    """Test ModelZoo predefined configurations."""

    def test_tiny_config(self):
        """Test tiny model configuration."""
        config = ModelZoo.tiny()
        assert isinstance(config, LLMConfig)
        assert config.dim == 256
        assert config.n_layers == 6
        assert config.n_heads == 8
        assert config.head_dim == 32

    def test_small_config(self):
        """Test small model configuration."""
        config = ModelZoo.small()
        assert config.dim == 768
        assert config.n_layers == 12
        assert config.n_heads == 12

    def test_medium_config(self):
        """Test medium model configuration."""
        config = ModelZoo.medium()
        assert config.dim == 1024
        assert config.n_layers == 24

    def test_large_config(self):
        """Test large model configuration."""
        config = ModelZoo.large()
        assert config.dim == 1536
        assert config.n_layers == 24

    def test_xl_config(self):
        """Test XL model configuration."""
        config = ModelZoo.xl()
        assert config.dim == 2048
        assert config.n_layers == 24

    def test_llama_7b_config(self):
        """Test LLaMA 7B configuration."""
        config = ModelZoo.llama_7b()
        assert config.dim == 4096
        assert config.n_layers == 32
        assert config.n_heads == 32
        assert config.n_kv_heads == 32

    def test_llama_13b_config(self):
        """Test LLaMA 13B configuration."""
        config = ModelZoo.llama_13b()
        assert config.dim == 5120
        assert config.n_layers == 40

    def test_llama2_70b_config(self):
        """Test LLaMA 2 70B configuration with GQA."""
        config = ModelZoo.llama2_70b()
        assert config.dim == 8192
        assert config.n_layers == 80
        assert config.n_heads == 64
        assert config.n_kv_heads == 8  # GQA
        assert config.ffn_dim_multiplier == 1.3

    def test_deepseek_r1_config(self):
        """Test DeepSeek R1 configuration."""
        config = ModelZoo.deepseek_r1()
        assert config.dim == 7168
        assert config.n_layers == 61
        assert config.vocab_size == 129280

    def test_list_models(self):
        """Test list_models returns all model names."""
        models = ModelZoo.list_models()
        assert isinstance(models, list)
        assert len(models) == 9
        assert "tiny" in models
        assert "llama_7b" in models
        assert "deepseek_r1" in models

    def test_get_by_name(self):
        """Test getting config by name."""
        config = ModelZoo.get("small")
        assert config.dim == 768

        config2 = ModelZoo.get("llama_7b")
        assert config2.dim == 4096

    def test_get_invalid_name(self):
        """Test getting invalid model name raises error."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            ModelZoo.get("invalid")

    def test_param_counts_reasonable(self):
        """Test parameter counts are in reasonable ranges."""
        tiny = ModelZoo.tiny()
        tiny_counter = ParameterCounter(tiny)
        tiny_params = tiny_counter.count_total()["total"]
        assert 20_000_000 < tiny_params < 35_000_000

        small = ModelZoo.small()
        small_counter = ParameterCounter(small)
        small_params = small_counter.count_total()["total"]
        assert 100_000_000 < small_params < 150_000_000

        llama7b = ModelZoo.llama_7b()
        llama7b_counter = ParameterCounter(llama7b)
        llama7b_params = llama7b_counter.count_total()["total"]
        assert 6_000_000_000 < llama7b_params < 8_000_000_000

    def test_configs_increasing_params(self):
        """Test configs have increasing parameter counts."""
        configs = [
            ModelZoo.tiny(),
            ModelZoo.small(),
            ModelZoo.medium(),
            ModelZoo.large(),
            ModelZoo.xl()
        ]

        params = []
        for config in configs:
            counter = ParameterCounter(config)
            params.append(counter.count_total()["total"])

        # Check strictly increasing
        for i in range(len(params) - 1):
            assert params[i] < params[i + 1], f"Params not increasing: {params}"


class TestConfigBuilder:
    """Test ConfigBuilder chainable API."""

    def test_default_build(self):
        """Test building with defaults."""
        builder = ConfigBuilder()
        config = builder.build()
        assert isinstance(config, LLMConfig)
        assert config.dim == 512
        assert config.n_layers == 8

    def test_chainable_api(self):
        """Test chainable setter methods."""
        config = (ConfigBuilder()
                  .set_dim(1024)
                  .set_layers(16)
                  .set_heads(16, head_dim=64)
                  .set_vocab(50000)
                  .build())

        assert config.dim == 1024
        assert config.n_layers == 16
        assert config.n_heads == 16
        assert config.head_dim == 64
        assert config.vocab_size == 50000

    def test_set_kv_heads(self):
        """Test setting KV heads for GQA."""
        config = (ConfigBuilder()
                  .set_dim(2048)
                  .set_heads(32, head_dim=64)
                  .set_kv_heads(8)
                  .build())

        assert config.n_kv_heads == 8
        assert config.effective_n_kv_heads == 8

    def test_set_ffn_multiplier(self):
        """Test setting FFN multiplier."""
        config = (ConfigBuilder()
                  .set_dim(1024)
                  .set_ffn_multiplier(1.5)
                  .build())

        assert config.ffn_dim_multiplier == 1.5

    def test_set_tied_embeddings(self):
        """Test setting tied embeddings."""
        config = (ConfigBuilder()
                  .set_tied_embeddings(True)
                  .build())

        assert config.tied_embeddings is True

    def test_validation_dim_divisible_by_heads(self):
        """Test validation catches dim not divisible by n_heads."""
        builder = ConfigBuilder().set_dim(1000).set_heads(16)
        messages = builder.validate()

        errors = [m for m in messages if m.startswith("ERROR")]
        assert len(errors) > 0
        assert "divisible by n_heads" in errors[0]

    def test_validation_heads_divisible_by_kv_heads(self):
        """Test validation catches n_heads not divisible by n_kv_heads."""
        builder = (ConfigBuilder()
                   .set_dim(1024)
                   .set_heads(16)
                   .set_kv_heads(5))

        messages = builder.validate()
        errors = [m for m in messages if m.startswith("ERROR")]
        assert len(errors) > 0
        assert "divisible by n_kv_heads" in errors[0]

    def test_validation_head_dim_power_of_two(self):
        """Test validation warns about non-power-of-2 head_dim."""
        builder = (ConfigBuilder()
                   .set_dim(960)
                   .set_heads(15, head_dim=64))

        messages = builder.validate()
        # Should pass (64 is power of 2)
        warnings = [m for m in messages if m.startswith("WARNING") and "power of 2" in m]
        assert len(warnings) == 0

        # Test with non-power-of-2
        builder2 = (ConfigBuilder()
                    .set_dim(900)
                    .set_heads(15, head_dim=60))

        messages2 = builder2.validate()
        warnings2 = [m for m in messages2 if m.startswith("WARNING") and "power of 2" in m]
        assert len(warnings2) > 0

    def test_build_with_validation_error_raises(self):
        """Test build raises on validation errors."""
        builder = ConfigBuilder().set_dim(1000).set_heads(16)

        with pytest.raises(ValueError):
            builder.build()

    def test_valid_config_builds_successfully(self):
        """Test valid config builds without errors."""
        config = (ConfigBuilder()
                  .set_dim(1024)
                  .set_heads(16, head_dim=64)
                  .set_kv_heads(8)
                  .build())

        assert config.dim == 1024
        assert config.n_heads == 16


class TestConfigComparator:
    """Test ConfigComparator functionality."""

    def test_add_configs(self):
        """Test adding configs for comparison."""
        comparator = ConfigComparator()
        comparator.add("tiny", ModelZoo.tiny())
        comparator.add("small", ModelZoo.small())

        assert len(comparator.configs) == 2

    def test_compare_params(self):
        """Test comparing parameter counts."""
        comparator = ConfigComparator()
        comparator.add("tiny", ModelZoo.tiny())
        comparator.add("small", ModelZoo.small())

        result = comparator.compare_params()

        assert "tiny" in result
        assert "small" in result
        assert "total" in result["tiny"]
        assert "attention_per_layer" in result["tiny"]
        assert "ffn_per_layer" in result["tiny"]
        assert "embedding" in result["tiny"]

        # Small should have more params
        assert result["small"]["total"] > result["tiny"]["total"]

    def test_compare_compute(self):
        """Test comparing FLOPs."""
        comparator = ConfigComparator()
        comparator.add("tiny", ModelZoo.tiny())
        comparator.add("small", ModelZoo.small())

        result = comparator.compare_compute(seq_len=1024, batch_size=1)

        assert "tiny" in result
        assert "small" in result
        assert "total_flops" in result["tiny"]
        assert "attention_flops" in result["tiny"]
        assert "ffn_flops" in result["tiny"]

        # Small should have more FLOPs
        assert result["small"]["total_flops"] > result["tiny"]["total_flops"]

    def test_find_closest(self):
        """Test finding closest config to target params."""
        comparator = ConfigComparator()
        comparator.add("tiny", ModelZoo.tiny())
        comparator.add("small", ModelZoo.small())
        comparator.add("medium", ModelZoo.medium())

        # Target closer to small
        name, config = comparator.find_closest(120_000_000)
        assert name == "small"

        # Target closer to medium
        name2, config2 = comparator.find_closest(350_000_000)
        assert name2 == "medium"

    def test_find_closest_empty_raises(self):
        """Test find_closest raises when no configs."""
        comparator = ConfigComparator()

        with pytest.raises(ValueError, match="No configurations registered"):
            comparator.find_closest(100_000_000)

    def test_generate_table(self):
        """Test generating ASCII table."""
        comparator = ConfigComparator()
        comparator.add("tiny", ModelZoo.tiny())
        comparator.add("small", ModelZoo.small())

        table = comparator.generate_table()

        assert isinstance(table, str)
        assert "Model" in table
        assert "Params" in table
        assert "tiny" in table
        assert "small" in table
        assert "===" in table

    def test_generate_table_empty(self):
        """Test generating table with no configs."""
        comparator = ConfigComparator()
        table = comparator.generate_table()

        assert "No configurations" in table


class TestScalingConfigGenerator:
    """Test ScalingConfigGenerator functionality."""

    def test_scale_width(self):
        """Test scaling width (dim)."""
        base = ModelZoo.tiny()
        generator = ScalingConfigGenerator(base)

        scaled = generator.scale_width(2.0)

        assert scaled.dim == base.dim * 2
        assert scaled.n_layers == base.n_layers
        # Heads should scale proportionally
        assert scaled.n_heads == base.n_heads * 2

    def test_scale_depth(self):
        """Test scaling depth (n_layers)."""
        base = ModelZoo.tiny()
        generator = ScalingConfigGenerator(base)

        scaled = generator.scale_depth(2.0)

        assert scaled.dim == base.dim
        assert scaled.n_layers == base.n_layers * 2

    def test_scale_uniform(self):
        """Test uniform scaling (both width and depth)."""
        base = ModelZoo.tiny()
        generator = ScalingConfigGenerator(base)

        scaled = generator.scale_uniform(4.0)

        # Both should scale by sqrt(4) = 2
        assert scaled.dim == base.dim * 2
        assert scaled.n_layers == base.n_layers * 2

    def test_generate_family_default_scales(self):
        """Test generating family with default scales."""
        base = ModelZoo.tiny()
        generator = ScalingConfigGenerator(base)

        family = generator.generate_family()

        assert isinstance(family, dict)
        assert "0.25x" in family
        assert "0.5x" in family
        assert "1.0x" in family
        assert "2.0x" in family
        assert "4.0x" in family

        # 1.0x should match base params
        base_counter = ParameterCounter(base)
        scaled_counter = ParameterCounter(family["1.0x"])
        base_params = base_counter.count_total()["total"]
        scaled_params = scaled_counter.count_total()["total"]

        # Should be close (allowing for rounding)
        assert abs(base_params - scaled_params) / base_params < 0.1

    def test_generate_family_custom_scales(self):
        """Test generating family with custom scales."""
        base = ModelZoo.tiny()
        generator = ScalingConfigGenerator(base)

        family = generator.generate_family([0.5, 1.0, 3.0])

        assert len(family) == 3
        assert "0.5x" in family
        assert "1.0x" in family
        assert "3.0x" in family

    def test_param_count_scales(self):
        """Test parameter counts scale appropriately."""
        base = ModelZoo.small()
        generator = ScalingConfigGenerator(base)

        family = generator.generate_family([0.5, 1.0, 2.0])

        base_counter = ParameterCounter(base)
        base_params = base_counter.count_total()["total"]

        half_counter = ParameterCounter(family["0.5x"])
        half_params = half_counter.count_total()["total"]

        double_counter = ParameterCounter(family["2.0x"])
        double_params = double_counter.count_total()["total"]

        # 2x should have more params than 1x, 1x more than 0.5x
        assert half_params < base_params < double_params

    def test_estimate_scaling_exponent(self):
        """Test estimating scaling exponent."""
        base = ModelZoo.small()
        generator = ScalingConfigGenerator(base)

        exponent = generator.estimate_scaling_exponent()

        # For uniform scaling, exponent varies based on architecture
        # Typically between 1.0-2.0 depending on embedding vs layer params
        assert 1.0 < exponent < 2.0

    def test_scale_with_gqa(self):
        """Test scaling config with GQA."""
        base = ModelZoo.llama2_70b()
        generator = ScalingConfigGenerator(base)

        scaled = generator.scale_width(0.5)

        # KV heads should also scale
        assert scaled.n_kv_heads == base.n_kv_heads // 2


class TestEdgeCases:
    """Test edge cases and special configurations."""

    def test_tied_embeddings(self):
        """Test config with tied embeddings."""
        config = (ConfigBuilder()
                  .set_dim(512)
                  .set_tied_embeddings(True)
                  .build())

        counter = ParameterCounter(config)
        output_head = counter.count_output_head()

        assert output_head == 0

    def test_single_layer_config(self):
        """Test single layer configuration."""
        config = (ConfigBuilder()
                  .set_dim(512)
                  .set_layers(1)
                  .set_heads(8)
                  .build())

        assert config.n_layers == 1
        counter = ParameterCounter(config)
        total = counter.count_total()["total"]
        assert total > 0

    def test_missing_head_dim_inferred(self):
        """Test head_dim is inferred when missing."""
        config = (ConfigBuilder()
                  .set_dim(512)
                  .set_heads(8)
                  .build())

        assert config.head_dim is None
        assert config.effective_head_dim == 64  # 512 / 8

    def test_config_with_only_head_dim(self):
        """Test config with only head_dim specified."""
        config = ConfigBuilder().set_dim(512).set_heads(8, head_dim=64).build()

        assert config.head_dim == 64
        assert config.n_heads == 8
        assert config.effective_head_dim == 64

    def test_small_scale_factor(self):
        """Test very small scaling factor."""
        base = ModelZoo.small()
        generator = ScalingConfigGenerator(base)

        scaled = generator.scale_uniform(0.1)

        # Should still have at least 1 layer
        assert scaled.n_layers >= 1
        assert scaled.dim > 0
