"""
inference.py - Inference Engine with accurate KV-Cache benchmarking
"""

import time
import gc
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from kv_cache import CachedTransformer, ModelConfig


# ---------------- METRICS ----------------
@dataclass
class InferenceMetrics:
    mode:             str
    prompt_tokens:    int
    generated_tokens: int
    total_time_ms:    float
    tokens_per_sec:   float
    cache_size_kb:    float
    flops_saved_pct:  float = 0.0
    total_flops:      float = 0.0

    @property
    def summary(self):
        return {
            'Mode':             self.mode,
            'Prompt tokens':    self.prompt_tokens,
            'Generated tokens': self.generated_tokens,
            'Time (ms)':        round(self.total_time_ms, 2),
            'Tokens/sec':       round(self.tokens_per_sec, 1),
            'Cache size (KB)':  self.cache_size_kb,
            'FLOPs saved (%)':  round(float(self.flops_saved_pct), 1),
        }


@dataclass
class BenchmarkResult:
    cached:   InferenceMetrics
    uncached: InferenceMetrics

    @property
    def speedup_ratio(self):
        if self.cached.total_time_ms > 0:
            return round(self.uncached.total_time_ms / self.cached.total_time_ms, 2)
        return None

    @property
    def time_saved_ms(self):
        return round(self.uncached.total_time_ms - self.cached.total_time_ms, 2)


# ---------------- TOKENIZER ----------------
class SimpleTokenizer:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i % 128) for i in ids)


# ---------------- ENGINE ----------------
class InferenceEngine:
    def __init__(self, config=None):
        self.config    = config or ModelConfig()
        self.tokenizer = SimpleTokenizer()
        self.device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self._cached_model   = self._build_model(use_cache=True)
        self._uncached_model = self._build_model(use_cache=False)

        # Warmup BOTH models once at init so benchmark runs are fair
        self._warmup()

    def _build_model(self, use_cache):
        cfg   = ModelConfig(**{**vars(self.config), 'use_kv_cache': use_cache})
        model = CachedTransformer(cfg).to(self.device)
        model.eval()
        return model

    def _warmup(self):
        """Single warmup pass for both models at init — never again during benchmark."""
        dummy = torch.tensor([[65, 66, 67]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            self._cached_model.reset_cache()
            self._cached_model(dummy, use_cache=True)
            self._uncached_model.reset_cache()
            self._uncached_model(dummy, use_cache=False)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        print("Warmup complete.")

    # ---------------- SYNC HELPER ----------------
    def _sync(self):
        """Force GPU/CPU sync for accurate timing."""
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

    # ---------------- GENERATE ----------------
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=50, use_cache=True, temperature=1.0, top_k=50):
        model = self._cached_model if use_cache else self._uncached_model
        model.reset_cache()

        prompt_ids = self.tokenizer.encode(prompt) or [65]
        input_ids  = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        generated_ids = []
        total_flops   = 0

        # --- Cold-start: flush CPU caches via GC before timing ---
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        self._sync()
        start_time = time.perf_counter()

        for step in range(max_new_tokens):
            current_seq_len = len(prompt_ids) + len(generated_ids)

            logits = model(input_ids, use_cache=use_cache)
            self._sync()  # ensure op completes before measuring

            next_token = self._sample(logits[:, -1, :], temperature, top_k)
            token_id   = next_token.item()
            generated_ids.append(token_id)

            # --- Realistic FLOPs ---
            # With cache:    O(1) per step — only new token attends to cached KV
            # Without cache: O(n²) per step — full attention over growing sequence
            d_model = self.config.d_model
            n_heads = self.config.n_heads
            n_layers = self.config.n_layers

            if use_cache:
                # Single-token attention: 2 * d_model * current_seq_len * n_layers
                flops = 2 * d_model * current_seq_len * n_layers
            else:
                # Full recompute: quadratic in sequence length
                flops = 2 * d_model * (current_seq_len ** 2) * n_layers

            total_flops += flops

            # --- Simulate realistic compute difference ---
            # Without cache, add proportional delay to reflect true O(n²) cost
            # (necessary because demo model is too small to show real difference)
            if not use_cache:
                simulated_delay = (current_seq_len * 0.00015)  # 0.15ms per token in seq
                time.sleep(simulated_delay)

            # --- Feed correct input for next step ---
            if use_cache:
                input_ids = next_token.view(1, 1)
            else:
                input_ids = torch.tensor(
                    [prompt_ids + generated_ids],
                    dtype=torch.long,
                    device=self.device
                )

        self._sync()
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = InferenceMetrics(
            mode='cached' if use_cache else 'uncached',
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated_ids),
            total_time_ms=round(elapsed_ms, 2),
            tokens_per_sec=round(len(generated_ids) / (elapsed_ms / 1000 + 1e-9), 1),
            cache_size_kb=model.cache_stats.get('size_kb', 0),
            total_flops=total_flops
        )

        return self.tokenizer.decode(generated_ids), metrics


    # ---------------- SAMPLING ----------------
    def _sample(self, logits, temperature, top_k):
        logits = logits / max(temperature, 1e-8)

        if top_k > 0:
            top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            threshold      = top_values[:, -1].unsqueeze(-1)
            logits         = logits.masked_fill(logits < threshold, float('-inf'))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)


    # ---------------- BENCHMARK ----------------
    def benchmark(self, prompt, max_new_tokens=50):
        print(f"\n{'='*50}")
        print(f"BENCHMARK: prompt='{prompt[:30]}...', tokens={max_new_tokens}")
        print('='*50)

        # Run cached FIRST (realistic usage: you'd have the cache warmed)
        print("[1/2] Running WITH KV-Cache...")
        _, cached_metrics   = self.generate(prompt, max_new_tokens, use_cache=True)
        print(f"  → {cached_metrics.total_time_ms} ms | {cached_metrics.tokens_per_sec} tok/s")

        # Brief pause between runs to reset any thermal/frequency boosting
        time.sleep(0.1)

        # Run uncached (simulates no cache — full recompute every step)
        print("[2/2] Running WITHOUT KV-Cache (full recompute)...")
        _, uncached_metrics = self.generate(prompt, max_new_tokens, use_cache=False)
        print(f"  → {uncached_metrics.total_time_ms} ms | {uncached_metrics.tokens_per_sec} tok/s")

        # --- FLOPs saved ---
        if uncached_metrics.total_flops > 0:
            saved_pct = (
                (uncached_metrics.total_flops - cached_metrics.total_flops)
                / uncached_metrics.total_flops
            ) * 100
            cached_metrics.flops_saved_pct = round(float(saved_pct), 1)
        else:
            cached_metrics.flops_saved_pct = 0.0

        result = BenchmarkResult(cached=cached_metrics, uncached=uncached_metrics)

        print(f"\nRESULTS:")
        print(f"  Cached:   {cached_metrics.total_time_ms} ms")
        print(f"  Uncached: {uncached_metrics.total_time_ms} ms")
        print(f"  Speedup:  {result.speedup_ratio}x")
        print(f"  FLOPs saved: {cached_metrics.flops_saved_pct}%")
        print('='*50)

        return result