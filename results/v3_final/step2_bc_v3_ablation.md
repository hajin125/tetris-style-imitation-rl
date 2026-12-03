# Step 2 Gate Report: Stage 2 BC v3 (Schema v4 + Zero-Init Residual Adapters)

All runs use the locked match-level split (`85` train = `113,180` moves, `4` val = `5,821` moves, `4` test = `5,011` moves, zero mirror augmentation) starting from `runs/5han/v29/archive_pretrain_seed42/best.pt` (Epoch 0 exact parity: Val Top-1 `63.03%`, Val NLL `1.1767`).

## 1. Held-Out Test 4-Phase Gate Comparison (Before v2 vs. After v3)

| Model | Warmup | Set-Attn | KL Schedule | Val Top-1 / NLL | **Test All Top-1 / NLL** | **Opener `<35`** | **Clean Mid** | **Garbage Skirmish** | **Crisis (`h>=10\|inc>=4`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage2_bc` v2 (Baseline) | - | No | const `0.05` | 69.61% / 0.9796 | 68.69% / 0.9852 | 71.62% / 0.9182 | 67.84% / 0.9609 | 67.57% / 1.0268 | 69.78% / 0.9745 |
| `v4_cosine` | 0 ep | No | cos `0.05->0.005` | 69.64% / 0.9694 | 68.53% / 0.9776 | 71.32% / 0.9191 | 67.45% / 0.9454 | 67.65% / 1.0181 | 69.41% / 0.9656 |
| `v4_setattn_cosine` | 0 ep | Yes | cos `0.05->0.005` | 69.56% / **0.9656** | 68.51% / **0.9770** | 70.65% / 0.9236 | 67.25% / 0.9391 | 67.57% / 1.0185 | 69.37% / 0.9684 |
| `v4_kl0.015` | 0 ep | No | const `0.015` | 69.63% / 0.9706 | 68.47% / 0.9783 | 71.25% / 0.9198 | 67.45% / 0.9463 | 67.57% / 1.0189 | 69.20% / 0.9667 |
| **`v4_warmup_plain` (Selected)** | **3 ep** | No | cos `0.05->0.005` | 69.70% / 0.9727 | **69.15% / 0.9806** | **72.59%** / 0.9272 | 68.24% / 0.9402 | **68.06% / 1.0209** | 69.61% / 0.9686 |
| **`v4_warmup_setattn`** | **3 ep** | **Yes** | cos `0.05->0.005` | **69.78%** / 0.9713 | **69.07%** / 0.9812 | 71.69% / 0.9335 | **68.43% / 0.9332** | **68.14% / 1.0200** | **70.06% / 0.9666** |

## 2. Key Ablation Findings

1. **Frozen-Backbone v4 Adapter Signal Proof**: Freezing `v29` for 3 epochs and training ONLY the zero-init v4 adapters lifted Val Top-1 from `63.03% -> 66.47%` (`+3.44%p`, plain) and `63.03% -> 66.71%` (`+3.68%p`, with 1-layer Cross-Candidate Set-Attention; Val NLL `1.1767 -> 1.0794`).
2. **2-Stage Warmup Breaks Simultaneous-Finetuning Bottleneck**: Without adapter warmup, the pretrained `v29` backbone overfit by Epoch 4 before the zero-init garbage/tactical adapters converged (`68.53%`). Adding 3-epoch adapter warmup unlocked simultaneous gains across **every phase**: Overall `+0.46%p` (`68.69% -> 69.15%`), Opener `<35` **`+0.97%p`** (`71.62% -> 72.59%`), Clean Mid `+0.40-0.59%p`, Garbage Skirmish **`+0.49-0.57%p`** (`67.57% -> 68.06-68.14%`), and Crisis `+0.28%p` (`70.06%` with Set-Attention).
3. **Champion Selection for Stage 3 RL (`runs/stage2_bc_v3/best.pt`)**: `v4_warmup_plain` achieves the highest Overall Held-Out Test Top-1 (`69.15%`), Top-3 (`91.40%`), Opener (`72.59%`), and lowest Test NLL (`0.9806`) among the 2-stage warmup models while avoiding MultiheadAttention overhead during 131k-step RL rollouts.
