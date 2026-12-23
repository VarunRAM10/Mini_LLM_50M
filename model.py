"""Phase 2: decoder-only Transformer. Input [batch, time], output [batch, time, vocab]."""
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192 
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    ffn_hidden_dim: int = 1536
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self):
        if min(self.vocab_size, self.d_model, self.n_layers, self.n_heads,
               self.n_kv_heads, self.ffn_hidden_dim, self.max_seq_len,
               self.rope_theta, self.norm_eps) <= 0:
            raise ValueError("All dimensions, rope_theta and norm_eps must be positive")
        if self.d_model % self.n_heads or self.head_dim % 2:
            raise ValueError("d_model must divide evenly into even-sized RoPE heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class KVCache:
    """One layer's generation state. Keys have already been rotated by RoPE."""
    keys: mx.array | None = None
    values: mx.array | None = None

    @property
    def length(self) -> int:
        return 0 if self.keys is None else self.keys.shape[2]

    def append(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        # Keep only four KV heads per layer with the default configuration.
        start = self.length
        if start:
            k = mx.concatenate([self.keys, k], axis=2)
            v = mx.concatenate([self.values, v], axis=2)
        self.keys, self.values = k, v
        return k, v


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        kv_dim = cfg.n_kv_heads * cfg.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(cfg.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, cache: KVCache | None = None) -> mx.array:
        batch, time, width = x.shape
        cfg = self.cfg

        def split_heads(y, heads):
            # [batch, time, heads * dim] -> [batch, heads, time, dim]
            return y.reshape(batch, time, heads, cfg.head_dim).transpose(0, 2, 1, 3)

        q = split_heads(self.q_proj(x), cfg.n_heads)
        k = split_heads(self.k_proj(x), cfg.n_kv_heads)
        v = split_heads(self.v_proj(x), cfg.n_kv_heads)

        offset = 0 if cache is None else cache.length
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.append(k, v)

        # MLX shares each KV head across its query group. The causal mask
        # aligns new queries with the right edge of the cached key sequence.
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=cfg.head_dim ** -0.5, mask="causal"
        )
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(batch, time, width))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, hidden = cfg.d_model, cfg.ffn_hidden_dim
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def __call__(self, x: mx.array, cache: KVCache | None = None) -> mx.array:
        # Normalize each branch before computing its residual update.
        x = x + self.attn(self.attn_norm(x), cache)
        return x + self.ffn(self.ffn_norm(x))


class TinyLLM(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [DecoderBlock(cfg) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def make_cache(self) -> list[KVCache]:
        """Create a fresh cache for each independent prompt or batch."""
        return [KVCache() for _ in self.layers]

    def __call__(self, tokens: mx.array, cache: list[KVCache] | None = None) -> mx.array:
        """Return raw next-token scores. With a cache, pass only new tokens.

        Example: state = model.make_cache(); model(prompt, cache=state)
        Then model(next_token, cache=state) advances the same state in place.
        """
        if tokens.ndim != 2 or min(tokens.shape) == 0:
            raise ValueError("Expected a nonempty [batch, time] array of token IDs")
        batch, time = tokens.shape
        offset = 0
        if cache is not None:
            if len(cache) != len(self.layers):
                raise ValueError("Expected one KVCache per layer")
            offset = cache[0].length
            for entry in cache:
                if entry.length != offset or (offset and entry.keys.shape[0] != batch):
                    raise ValueError("Cache lengths or batch sizes disagree")
        if offset + time > self.cfg.max_seq_len:
            raise ValueError("Cached prefix and new tokens exceed max_seq_len")

        x = self.embed_tokens(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, None if cache is None else cache[i])
        x = self.norm(x)
        if self.cfg.tie_embeddings:
            return self.embed_tokens.as_linear(x)
        return self.lm_head(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar weights. Tied embeddings are registered once."""
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


if __name__ == "__main__":
    mx.random.seed(42)
    config = ModelConfig()
    model = TinyLLM(config)
    tokens = mx.random.randint(0, config.vocab_size, shape=(2, 64))
    logits = model(tokens)
    mx.eval(logits)
    print("Logits shape:", logits.shape)
    assert logits.shape == (2, 64, config.vocab_size)
    if not mx.all(mx.isfinite(logits)).item():
        raise FloatingPointError("Logits contain NaN or Inf")
    print("Finite logits: PASS")
    total = count_parameters(model)
    print(f"Trainable parameters: {total:,} ({total / 1e6:.2f}M)")

    # The prefix tests causality. The next chunk and final token test cache offsets.
    state = model.make_cache()

    for start, end in [(0, 48), (48, 63), (63, 64)]:
        chunk = model(tokens[:, start:end], cache=state)
        ref = logits[:, start:end]
        error = mx.abs(chunk - ref)

        print(f"Tokens {start}:{end}")
        print("Max error:", mx.max(error).item())
        print("Mean error:", mx.mean(error).item())

        assert mx.all(mx.isfinite(chunk)).item()

        if not mx.allclose(chunk, ref, rtol=1e-4, atol=1e-4).item():
            raise AssertionError("Cache consistency check failed")

    print("Causality and KV cache: PASS")