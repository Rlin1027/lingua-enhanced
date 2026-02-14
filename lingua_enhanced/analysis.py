"""Architecture analysis tools for LLM configurations.

Pure Python implementation for analyzing transformer architectures:
- Parameter counting
- FLOPs estimation
- Scaling law analysis
- Architecture comparison
"""

from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class LLMConfig:
    """Lightweight config mirroring BaseTransformerArgs."""

    dim: int = 512
    n_layers: int = 8
    head_dim: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None
    ffn_dim_multiplier: Optional[float] = None
    multiple_of: int = 256
    vocab_size: int = 32000
    max_seqlen: int = 1024
    tied_embeddings: bool = False

    @property
    def effective_n_heads(self) -> int:
        """Get effective number of heads."""
        if self.n_heads is not None:
            return self.n_heads
        if self.head_dim is not None:
            return self.dim // self.head_dim
        return 8  # default fallback

    @property
    def effective_head_dim(self) -> int:
        """Get effective head dimension."""
        if self.head_dim is not None:
            return self.head_dim
        return self.dim // self.effective_n_heads

    @property
    def effective_n_kv_heads(self) -> int:
        """Get effective number of KV heads (for GQA)."""
        if self.n_kv_heads is not None:
            return self.n_kv_heads
        return self.effective_n_heads

    @property
    def effective_ffn_dim(self) -> int:
        """Compute FFN hidden dimension using Lingua's formula."""
        multiplier = self.ffn_dim_multiplier or 1.0
        hidden_dim = int(2 * 4 * self.dim / 3 * multiplier)
        hidden_dim = self.multiple_of * ((hidden_dim + self.multiple_of - 1) // self.multiple_of)
        return hidden_dim


class ParameterCounter:
    """Count parameters in transformer architecture."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def count_embedding(self) -> int:
        """Count embedding parameters."""
        return self.config.vocab_size * self.config.dim

    def count_attention_per_layer(self) -> Dict[str, int]:
        """Count attention parameters per layer."""
        dim = self.config.dim
        n_heads = self.config.effective_n_heads
        n_kv_heads = self.config.effective_n_kv_heads
        head_dim = self.config.effective_head_dim

        wq = n_heads * head_dim * dim
        wk = n_kv_heads * head_dim * dim
        wv = n_kv_heads * head_dim * dim
        wo = n_heads * head_dim * dim

        return {
            "wq": wq,
            "wk": wk,
            "wv": wv,
            "wo": wo,
            "total": wq + wk + wv + wo
        }

    def count_ffn_per_layer(self) -> Dict[str, int]:
        """Count FFN parameters per layer (SwiGLU has 3 matrices)."""
        dim = self.config.dim
        ffn_dim = self.config.effective_ffn_dim

        w1 = dim * ffn_dim
        w2 = ffn_dim * dim
        w3 = dim * ffn_dim

        return {
            "w1": w1,
            "w2": w2,
            "w3": w3,
            "total": w1 + w2 + w3
        }

    def count_norm_per_layer(self) -> Dict[str, int]:
        """Count normalization parameters per layer."""
        dim = self.config.dim
        return {
            "attention_norm": dim,
            "ffn_norm": dim,
            "total": 2 * dim
        }

    def count_output_head(self) -> int:
        """Count output head parameters."""
        if self.config.tied_embeddings:
            return 0
        return self.config.vocab_size * self.config.dim

    def count_total(self) -> Dict[str, int]:
        """Count total parameters."""
        embedding = self.count_embedding()
        per_layer_attn = self.count_attention_per_layer()["total"]
        per_layer_ffn = self.count_ffn_per_layer()["total"]
        per_layer_norm = self.count_norm_per_layer()["total"]
        output_head = self.count_output_head()

        per_layer_total = per_layer_attn + per_layer_ffn + per_layer_norm
        total = embedding + (per_layer_total * self.config.n_layers) + output_head
        total_without_embedding = total - embedding

        return {
            "embedding": embedding,
            "per_layer_attn": per_layer_attn,
            "per_layer_ffn": per_layer_ffn,
            "per_layer_norm": per_layer_norm,
            "output_head": output_head,
            "total": total,
            "total_without_embedding": total_without_embedding
        }

    def format_count(self, count: int) -> str:
        """Format parameter count as human-readable string."""
        if count >= 1_000_000_000:
            return f"{count / 1_000_000_000:.1f}B"
        elif count >= 1_000_000:
            return f"{count / 1_000_000:.1f}M"
        elif count >= 1_000:
            return f"{count / 1_000:.1f}K"
        else:
            return str(count)


class FLOPsEstimator:
    """Estimate FLOPs for transformer operations."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def estimate_forward_flops(self, seq_len: Optional[int] = None, batch_size: int = 1) -> Dict[str, int]:
        """Estimate forward pass FLOPs."""
        if seq_len is None:
            seq_len = self.config.max_seqlen

        dim = self.config.dim
        n_heads = self.config.effective_n_heads
        n_kv_heads = self.config.effective_n_kv_heads
        head_dim = self.config.effective_head_dim
        ffn_dim = self.config.effective_ffn_dim
        n_layers = self.config.n_layers

        # Attention QKV projection (approximate with GQA)
        # Q: batch * seq * dim * (n_heads * head_dim)
        # K, V: batch * seq * dim * (n_kv_heads * head_dim)
        qkv_flops = 2 * batch_size * seq_len * dim * (
            n_heads * head_dim + 2 * n_kv_heads * head_dim
        )

        # Attention score: batch * n_heads * seq * seq * head_dim
        score_flops = 2 * batch_size * n_heads * seq_len * seq_len * head_dim

        # Attention output projection
        out_flops = 2 * batch_size * seq_len * (n_heads * head_dim) * dim

        attention_flops = (qkv_flops + score_flops + out_flops) * n_layers

        # FFN (SwiGLU has 3 matrices)
        ffn_flops = 3 * 2 * batch_size * seq_len * dim * ffn_dim * n_layers

        per_layer_flops = (qkv_flops + score_flops + out_flops +
                          3 * 2 * batch_size * seq_len * dim * ffn_dim)

        return {
            "attention_flops": attention_flops,
            "ffn_flops": ffn_flops,
            "per_layer_flops": per_layer_flops,
            "total_flops": attention_flops + ffn_flops
        }

    def estimate_backward_flops(self, seq_len: Optional[int] = None, batch_size: int = 1) -> Dict[str, int]:
        """Estimate backward pass FLOPs (~2x forward)."""
        forward = self.estimate_forward_flops(seq_len, batch_size)
        return {
            "attention_flops": forward["attention_flops"] * 2,
            "ffn_flops": forward["ffn_flops"] * 2,
            "per_layer_flops": forward["per_layer_flops"] * 2,
            "total_flops": forward["total_flops"] * 2
        }

    def estimate_step_flops(self, seq_len: Optional[int] = None, batch_size: int = 1) -> Dict[str, int]:
        """Estimate training step FLOPs (forward + backward)."""
        forward = self.estimate_forward_flops(seq_len, batch_size)
        backward = self.estimate_backward_flops(seq_len, batch_size)
        return {
            "forward_flops": forward["total_flops"],
            "backward_flops": backward["total_flops"],
            "total_flops": forward["total_flops"] + backward["total_flops"]
        }

    def flops_per_token(self) -> int:
        """Approximate FLOPs per token (≈ 6 * total_params for transformers)."""
        counter = ParameterCounter(self.config)
        total_params = counter.count_total()["total"]
        return 6 * total_params


class ScalingLawAnalyzer:
    """Analyze scaling laws for LLMs."""

    def __init__(self):
        # Chinchilla scaling law parameters
        self.A = 406.4
        self.B = 410.7
        self.alpha = 0.34
        self.beta = 0.28
        self.E = 1.69

    def chinchilla_optimal_tokens(self, params: int) -> int:
        """Compute optimal tokens for given parameters (Chinchilla: tokens ≈ 20 * params)."""
        return 20 * params

    def chinchilla_optimal_params(self, compute_budget: float) -> Dict[str, float]:
        """Given compute budget (FLOPs), find optimal params and tokens."""
        # Compute budget ≈ 6 * N * D (where N = params, D = tokens)
        # Chinchilla optimal: D ≈ 20 * N
        # So: C ≈ 6 * N * 20 * N = 120 * N^2
        # N ≈ sqrt(C / 120)
        optimal_params = int((compute_budget / 120) ** 0.5)
        optimal_tokens = self.chinchilla_optimal_tokens(optimal_params)

        return {
            "optimal_params": optimal_params,
            "optimal_tokens": optimal_tokens,
            "compute_budget": compute_budget
        }

    def estimate_loss(self, params: int, tokens: int) -> float:
        """Estimate loss using Chinchilla scaling law."""
        N = params
        D = tokens
        loss = self.A / (N ** self.alpha) + self.B / (D ** self.beta) + self.E
        return loss

    def compute_efficiency(self, config: LLMConfig, tokens_trained: int, compute_used: float) -> Dict[str, float]:
        """Compute MFU and hardware utilization."""
        counter = ParameterCounter(config)
        total_params = counter.count_total()["total"]

        # Theoretical compute for training
        theoretical_compute = 6 * total_params * tokens_trained

        # MFU (Model FLOPs Utilization)
        mfu = theoretical_compute / compute_used if compute_used > 0 else 0.0

        # Tokens per FLOP
        tokens_per_flop = tokens_trained / compute_used if compute_used > 0 else 0.0

        return {
            "mfu": mfu,
            "tokens_per_flop": tokens_per_flop
        }

    def recommend_config(self, target_params: int) -> LLMConfig:
        """Suggest config for target parameter count."""
        # Use standard LLM dimension ratios
        # Common ratios: dim:layers ≈ 1:0.015 for modern LLMs
        # head_dim typically 64 or 128

        if target_params < 100_000_000:  # < 100M
            dim = 512
            n_layers = 8
            head_dim = 64
        elif target_params < 500_000_000:  # < 500M
            dim = 1024
            n_layers = 16
            head_dim = 64
        elif target_params < 2_000_000_000:  # < 2B
            dim = 2048
            n_layers = 24
            head_dim = 64
        elif target_params < 10_000_000_000:  # < 10B
            dim = 4096
            n_layers = 32
            head_dim = 128
        else:  # >= 10B
            dim = 8192
            n_layers = 48
            head_dim = 128

        n_heads = dim // head_dim

        return LLMConfig(
            dim=dim,
            n_layers=n_layers,
            head_dim=head_dim,
            n_heads=n_heads
        )


class ArchitectureComparator:
    """Compare multiple LLM architectures."""

    def __init__(self):
        self.configs: Dict[str, LLMConfig] = {}

    def register(self, name: str, config: LLMConfig):
        """Add config for comparison."""
        self.configs[name] = config

    def compare(self) -> Dict[str, Dict]:
        """Compare all registered configs."""
        comparison = {}

        for name, config in self.configs.items():
            counter = ParameterCounter(config)
            flops_est = FLOPsEstimator(config)

            total_counts = counter.count_total()
            attn_counts = counter.count_attention_per_layer()
            ffn_counts = counter.count_ffn_per_layer()

            forward_flops = flops_est.estimate_forward_flops()

            attn_ratio = attn_counts["total"] / (attn_counts["total"] + ffn_counts["total"])
            ffn_ratio = ffn_counts["total"] / (attn_counts["total"] + ffn_counts["total"])

            comparison[name] = {
                "total_params": total_counts["total"],
                "total_params_formatted": counter.format_count(total_counts["total"]),
                "embedding_params": total_counts["embedding"],
                "per_layer_params": total_counts["per_layer_attn"] + total_counts["per_layer_ffn"] + total_counts["per_layer_norm"],
                "attention_params_per_layer": attn_counts["total"],
                "ffn_params_per_layer": ffn_counts["total"],
                "attention_ratio": attn_ratio,
                "ffn_ratio": ffn_ratio,
                "forward_flops": forward_flops["total_flops"],
                "flops_per_token": flops_est.flops_per_token(),
                "config": {
                    "dim": config.dim,
                    "n_layers": config.n_layers,
                    "n_heads": config.effective_n_heads,
                    "head_dim": config.effective_head_dim,
                    "n_kv_heads": config.effective_n_kv_heads,
                    "ffn_dim": config.effective_ffn_dim
                }
            }

        return comparison

    def generate_report(self) -> str:
        """Generate ASCII table comparison."""
        comparison = self.compare()

        if not comparison:
            return "No configurations registered for comparison."

        # Build header
        header = f"{'Model':<20} {'Params':<12} {'Dim':<8} {'Layers':<8} {'Heads':<8} {'Attn/FFN':<12} {'FLOPs/Token':<15}"
        separator = "=" * len(header)

        lines = [separator, header, separator]

        for name, data in comparison.items():
            attn_ffn = f"{data['attention_ratio']:.2f}/{data['ffn_ratio']:.2f}"
            flops_formatted = ParameterCounter(self.configs[name]).format_count(data['flops_per_token'])

            line = (
                f"{name:<20} "
                f"{data['total_params_formatted']:<12} "
                f"{data['config']['dim']:<8} "
                f"{data['config']['n_layers']:<8} "
                f"{data['config']['n_heads']:<8} "
                f"{attn_ffn:<12} "
                f"{flops_formatted:<15}"
            )
            lines.append(line)

        lines.append(separator)

        return "\n".join(lines)
