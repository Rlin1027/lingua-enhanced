"""Model configuration library for lingua-enhanced.

Provides predefined model configurations, builder pattern, comparison tools,
and scaling analysis for transformer architectures.
"""

from typing import Dict, List, Optional, Tuple
from lingua_enhanced.analysis import LLMConfig, ParameterCounter, FLOPsEstimator
import math


class ModelZoo:
    """Predefined model configurations with parameter counts."""

    @classmethod
    def tiny(cls) -> LLMConfig:
        """Tiny model (~25M params)."""
        return LLMConfig(
            dim=256,
            n_layers=6,
            n_heads=8,
            head_dim=32,
            vocab_size=32000,
            max_seqlen=512
        )

    @classmethod
    def small(cls) -> LLMConfig:
        """Small model (~125M params)."""
        return LLMConfig(
            dim=768,
            n_layers=12,
            n_heads=12,
            head_dim=64,
            vocab_size=32000,
            max_seqlen=2048
        )

    @classmethod
    def medium(cls) -> LLMConfig:
        """Medium model (~350M params)."""
        return LLMConfig(
            dim=1024,
            n_layers=24,
            n_heads=16,
            head_dim=64,
            vocab_size=32000,
            max_seqlen=2048
        )

    @classmethod
    def large(cls) -> LLMConfig:
        """Large model (~760M params)."""
        return LLMConfig(
            dim=1536,
            n_layers=24,
            n_heads=16,
            head_dim=96,
            vocab_size=32000,
            max_seqlen=2048
        )

    @classmethod
    def xl(cls) -> LLMConfig:
        """XL model (~1.3B params)."""
        return LLMConfig(
            dim=2048,
            n_layers=24,
            n_heads=32,
            head_dim=64,
            vocab_size=32000,
            max_seqlen=2048
        )

    @classmethod
    def llama_7b(cls) -> LLMConfig:
        """LLaMA 7B configuration."""
        return LLMConfig(
            dim=4096,
            n_layers=32,
            n_heads=32,
            head_dim=128,
            n_kv_heads=32,
            vocab_size=32000,
            max_seqlen=4096,
            multiple_of=256
        )

    @classmethod
    def llama_13b(cls) -> LLMConfig:
        """LLaMA 13B configuration."""
        return LLMConfig(
            dim=5120,
            n_layers=40,
            n_heads=40,
            head_dim=128,
            n_kv_heads=40,
            vocab_size=32000,
            max_seqlen=4096,
            multiple_of=256
        )

    @classmethod
    def llama2_70b(cls) -> LLMConfig:
        """LLaMA 2 70B configuration with GQA."""
        return LLMConfig(
            dim=8192,
            n_layers=80,
            n_heads=64,
            head_dim=128,
            n_kv_heads=8,
            vocab_size=32000,
            max_seqlen=4096,
            ffn_dim_multiplier=1.3,
            multiple_of=256
        )

    @classmethod
    def deepseek_r1(cls) -> LLMConfig:
        """DeepSeek R1 (~671B MoE, dense equivalent approximation)."""
        return LLMConfig(
            dim=7168,
            n_layers=61,
            n_heads=128,
            head_dim=128,
            n_kv_heads=128,
            vocab_size=129280,
            max_seqlen=4096,
            multiple_of=256
        )

    @classmethod
    def list_models(cls) -> List[str]:
        """Return all available model names."""
        return [
            "tiny",
            "small",
            "medium",
            "large",
            "xl",
            "llama_7b",
            "llama_13b",
            "llama2_70b",
            "deepseek_r1"
        ]

    @classmethod
    def get(cls, name: str) -> LLMConfig:
        """Get config by name string.

        Args:
            name: Model name (e.g., 'tiny', 'llama_7b')

        Returns:
            LLMConfig instance

        Raises:
            ValueError: If model name not found
        """
        method_name = name.lower()
        if not hasattr(cls, method_name):
            available = ", ".join(cls.list_models())
            raise ValueError(f"Model '{name}' not found. Available: {available}")

        method = getattr(cls, method_name)
        return method()


class ConfigBuilder:
    """Chainable builder for LLMConfig with validation."""

    def __init__(self):
        """Initialize with default values."""
        self._dim = 512
        self._n_layers = 8
        self._head_dim = None
        self._n_heads = None
        self._n_kv_heads = None
        self._ffn_dim_multiplier = None
        self._multiple_of = 256
        self._vocab_size = 32000
        self._max_seqlen = 1024
        self._tied_embeddings = False

    def set_dim(self, dim: int) -> 'ConfigBuilder':
        """Set model dimension."""
        self._dim = dim
        return self

    def set_layers(self, n: int) -> 'ConfigBuilder':
        """Set number of layers."""
        self._n_layers = n
        return self

    def set_heads(self, n_heads: int, head_dim: Optional[int] = None) -> 'ConfigBuilder':
        """Set number of attention heads and optionally head dimension."""
        self._n_heads = n_heads
        if head_dim is not None:
            self._head_dim = head_dim
        return self

    def set_kv_heads(self, n: int) -> 'ConfigBuilder':
        """Set number of KV heads (for GQA)."""
        self._n_kv_heads = n
        return self

    def set_vocab(self, size: int) -> 'ConfigBuilder':
        """Set vocabulary size."""
        self._vocab_size = size
        return self

    def set_seqlen(self, length: int) -> 'ConfigBuilder':
        """Set maximum sequence length."""
        self._max_seqlen = length
        return self

    def set_ffn_multiplier(self, m: float) -> 'ConfigBuilder':
        """Set FFN dimension multiplier."""
        self._ffn_dim_multiplier = m
        return self

    def set_multiple_of(self, m: int) -> 'ConfigBuilder':
        """Set multiple_of constraint for FFN dimension."""
        self._multiple_of = m
        return self

    def set_tied_embeddings(self, tied: bool) -> 'ConfigBuilder':
        """Set whether embeddings are tied."""
        self._tied_embeddings = tied
        return self

    def validate(self) -> List[str]:
        """Validate configuration and return warnings/errors.

        Returns:
            List of validation messages (empty if valid)
        """
        messages = []

        # Compute effective values
        n_heads = self._n_heads if self._n_heads is not None else (
            self._dim // self._head_dim if self._head_dim is not None else 8
        )
        head_dim = self._head_dim if self._head_dim is not None else self._dim // n_heads
        n_kv_heads = self._n_kv_heads if self._n_kv_heads is not None else n_heads

        # Error: dim must be divisible by n_heads
        if self._dim % n_heads != 0:
            messages.append(f"ERROR: dim ({self._dim}) must be divisible by n_heads ({n_heads})")

        # Error: n_heads must be divisible by n_kv_heads
        if n_heads % n_kv_heads != 0:
            messages.append(f"ERROR: n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        # Warning: head_dim should be power of 2
        if head_dim > 0 and not (head_dim & (head_dim - 1) == 0):
            messages.append(f"WARNING: head_dim ({head_dim}) should be power of 2 for optimal performance")

        # Warning: FFN dim ratio check
        multiplier = self._ffn_dim_multiplier or 1.0
        ffn_dim = int(2 * 4 * self._dim / 3 * multiplier)
        ffn_ratio = ffn_dim / self._dim
        if ffn_ratio < 2.0 or ffn_ratio > 5.0:
            messages.append(f"WARNING: FFN dimension ratio ({ffn_ratio:.2f}) outside typical range [2.0, 5.0]")

        return messages

    def build(self) -> LLMConfig:
        """Build and return validated config.

        Returns:
            LLMConfig instance

        Raises:
            ValueError: If validation fails with errors
        """
        validation_messages = self.validate()
        errors = [msg for msg in validation_messages if msg.startswith("ERROR")]

        if errors:
            raise ValueError("\n".join(errors))

        return LLMConfig(
            dim=self._dim,
            n_layers=self._n_layers,
            head_dim=self._head_dim,
            n_heads=self._n_heads,
            n_kv_heads=self._n_kv_heads,
            ffn_dim_multiplier=self._ffn_dim_multiplier,
            multiple_of=self._multiple_of,
            vocab_size=self._vocab_size,
            max_seqlen=self._max_seqlen,
            tied_embeddings=self._tied_embeddings
        )


class ConfigComparator:
    """Compare multiple model configurations."""

    def __init__(self):
        """Initialize empty comparator."""
        self.configs: Dict[str, LLMConfig] = {}

    def add(self, name: str, config: LLMConfig):
        """Register config for comparison.

        Args:
            name: Configuration name
            config: LLMConfig instance
        """
        self.configs[name] = config

    def compare_params(self) -> Dict[str, Dict[str, int]]:
        """Compare parameter counts across configs.

        Returns:
            Dict mapping name to parameter breakdown
        """
        result = {}

        for name, config in self.configs.items():
            counter = ParameterCounter(config)
            counts = counter.count_total()
            attn = counter.count_attention_per_layer()
            ffn = counter.count_ffn_per_layer()

            result[name] = {
                "total": counts["total"],
                "attention_per_layer": attn["total"],
                "ffn_per_layer": ffn["total"],
                "embedding": counts["embedding"]
            }

        return result

    def compare_compute(self, seq_len: int = 2048, batch_size: int = 1) -> Dict[str, Dict[str, int]]:
        """Compare FLOPs across configs.

        Args:
            seq_len: Sequence length for FLOPs estimation
            batch_size: Batch size

        Returns:
            Dict mapping name to FLOPs breakdown
        """
        result = {}

        for name, config in self.configs.items():
            estimator = FLOPsEstimator(config)
            flops = estimator.estimate_forward_flops(seq_len, batch_size)

            result[name] = {
                "total_flops": flops["total_flops"],
                "attention_flops": flops["attention_flops"],
                "ffn_flops": flops["ffn_flops"],
                "per_layer_flops": flops["per_layer_flops"]
            }

        return result

    def find_closest(self, target_params: int) -> Tuple[str, LLMConfig]:
        """Find config closest to target parameter count.

        Args:
            target_params: Target parameter count

        Returns:
            Tuple of (name, config)

        Raises:
            ValueError: If no configs registered
        """
        if not self.configs:
            raise ValueError("No configurations registered")

        closest_name = None
        closest_diff = float('inf')

        for name, config in self.configs.items():
            counter = ParameterCounter(config)
            total = counter.count_total()["total"]
            diff = abs(total - target_params)

            if diff < closest_diff:
                closest_diff = diff
                closest_name = name

        return closest_name, self.configs[closest_name]

    def generate_table(self) -> str:
        """Generate ASCII comparison table.

        Returns:
            Formatted ASCII table string
        """
        if not self.configs:
            return "No configurations registered for comparison."

        # Collect data
        rows = []
        for name, config in self.configs.items():
            counter = ParameterCounter(config)
            estimator = FLOPsEstimator(config)

            counts = counter.count_total()
            attn = counter.count_attention_per_layer()
            ffn = counter.count_ffn_per_layer()
            flops = estimator.estimate_forward_flops()

            attn_ratio = attn["total"] / (attn["total"] + ffn["total"])
            ffn_ratio = ffn["total"] / (attn["total"] + ffn["total"])

            rows.append({
                "name": name,
                "params": counts["total"],
                "params_fmt": counter.format_count(counts["total"]),
                "dim": config.dim,
                "layers": config.n_layers,
                "heads": config.effective_n_heads,
                "attn_ratio": attn_ratio,
                "ffn_ratio": ffn_ratio,
                "flops": flops["total_flops"],
                "flops_fmt": counter.format_count(flops["total_flops"])
            })

        # Build table
        header = f"{'Model':<20} {'Params':<12} {'Dim':<8} {'Layers':<8} {'Heads':<8} {'Attn/FFN':<12} {'FLOPs':<15}"
        separator = "=" * len(header)

        lines = [separator, header, separator]

        for row in rows:
            attn_ffn = f"{row['attn_ratio']:.2f}/{row['ffn_ratio']:.2f}"
            line = (
                f"{row['name']:<20} "
                f"{row['params_fmt']:<12} "
                f"{row['dim']:<8} "
                f"{row['layers']:<8} "
                f"{row['heads']:<8} "
                f"{attn_ffn:<12} "
                f"{row['flops_fmt']:<15}"
            )
            lines.append(line)

        lines.append(separator)

        return "\n".join(lines)


class ScalingConfigGenerator:
    """Generate scaled variants of a base configuration."""

    def __init__(self, base_config: LLMConfig):
        """Initialize with base configuration.

        Args:
            base_config: Base LLMConfig to scale
        """
        self.base = base_config

    def scale_width(self, factor: float) -> LLMConfig:
        """Scale model width (dim and n_heads proportionally).

        Args:
            factor: Scaling factor (e.g., 2.0 doubles width)

        Returns:
            Scaled LLMConfig
        """
        new_dim = int(self.base.dim * factor)

        # Scale n_heads proportionally if specified
        if self.base.n_heads is not None:
            new_n_heads = max(1, int(self.base.n_heads * factor))
        else:
            new_n_heads = None

        # Scale n_kv_heads proportionally if specified
        if self.base.n_kv_heads is not None:
            new_n_kv_heads = max(1, int(self.base.n_kv_heads * factor))
        else:
            new_n_kv_heads = None

        return LLMConfig(
            dim=new_dim,
            n_layers=self.base.n_layers,
            head_dim=self.base.head_dim,
            n_heads=new_n_heads,
            n_kv_heads=new_n_kv_heads,
            ffn_dim_multiplier=self.base.ffn_dim_multiplier,
            multiple_of=self.base.multiple_of,
            vocab_size=self.base.vocab_size,
            max_seqlen=self.base.max_seqlen,
            tied_embeddings=self.base.tied_embeddings
        )

    def scale_depth(self, factor: float) -> LLMConfig:
        """Scale model depth (n_layers).

        Args:
            factor: Scaling factor (e.g., 2.0 doubles layers)

        Returns:
            Scaled LLMConfig
        """
        new_n_layers = max(1, int(self.base.n_layers * factor))

        return LLMConfig(
            dim=self.base.dim,
            n_layers=new_n_layers,
            head_dim=self.base.head_dim,
            n_heads=self.base.n_heads,
            n_kv_heads=self.base.n_kv_heads,
            ffn_dim_multiplier=self.base.ffn_dim_multiplier,
            multiple_of=self.base.multiple_of,
            vocab_size=self.base.vocab_size,
            max_seqlen=self.base.max_seqlen,
            tied_embeddings=self.base.tied_embeddings
        )

    def scale_uniform(self, factor: float) -> LLMConfig:
        """Scale both width and depth by sqrt(factor).

        Args:
            factor: Overall scaling factor (e.g., 4.0 means 2x width + 2x depth)

        Returns:
            Scaled LLMConfig
        """
        sqrt_factor = math.sqrt(factor)
        return self.scale_width(sqrt_factor).replace(
            n_layers=max(1, int(self.base.n_layers * sqrt_factor))
        )

    def generate_family(self, scales: Optional[List[float]] = None) -> Dict[str, LLMConfig]:
        """Generate family of scaled configs.

        Args:
            scales: List of scaling factors (default: [0.25, 0.5, 1.0, 2.0, 4.0])

        Returns:
            Dict mapping scale name to config
        """
        if scales is None:
            scales = [0.25, 0.5, 1.0, 2.0, 4.0]

        family = {}
        for scale in scales:
            name = f"{scale}x"
            family[name] = self.scale_uniform(scale)

        return family

    def estimate_scaling_exponent(self) -> float:
        """Estimate power law scaling exponent from config family.

        Returns:
            Estimated exponent (typically ~1.0 for uniform scaling)
        """
        # Generate family
        family = self.generate_family([0.5, 1.0, 2.0, 4.0])

        # Collect (log_params, log_scale) pairs
        log_params = []
        log_scales = []

        base_counter = ParameterCounter(self.base)
        base_params = base_counter.count_total()["total"]

        for scale_name, config in family.items():
            scale = float(scale_name.replace("x", ""))
            counter = ParameterCounter(config)
            params = counter.count_total()["total"]

            if params > 0 and base_params > 0:
                log_params.append(math.log(params / base_params))
                log_scales.append(math.log(scale))

        # Simple linear regression: log(params) = exponent * log(scale)
        if len(log_params) < 2:
            return 1.0

        # Use least squares
        n = len(log_params)
        mean_x = sum(log_scales) / n
        mean_y = sum(log_params) / n

        numerator = sum((log_scales[i] - mean_x) * (log_params[i] - mean_y)
                       for i in range(n))
        denominator = sum((log_scales[i] - mean_x) ** 2 for i in range(n))

        if denominator == 0:
            return 1.0

        exponent = numerator / denominator
        return exponent


# Helper method for ScalingConfigGenerator.scale_uniform
def _replace_config(config: LLMConfig, **kwargs) -> LLMConfig:
    """Create new LLMConfig with replaced fields."""
    return LLMConfig(
        dim=kwargs.get('dim', config.dim),
        n_layers=kwargs.get('n_layers', config.n_layers),
        head_dim=kwargs.get('head_dim', config.head_dim),
        n_heads=kwargs.get('n_heads', config.n_heads),
        n_kv_heads=kwargs.get('n_kv_heads', config.n_kv_heads),
        ffn_dim_multiplier=kwargs.get('ffn_dim_multiplier', config.ffn_dim_multiplier),
        multiple_of=kwargs.get('multiple_of', config.multiple_of),
        vocab_size=kwargs.get('vocab_size', config.vocab_size),
        max_seqlen=kwargs.get('max_seqlen', config.max_seqlen),
        tied_embeddings=kwargs.get('tied_embeddings', config.tied_embeddings)
    )


# Monkey-patch replace method onto LLMConfig
LLMConfig.replace = lambda self, **kwargs: _replace_config(self, **kwargs)
