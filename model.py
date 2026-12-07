# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# This is the actual "brain" — a neural network that reads the list of
# moves played so far in a game and predicts two things:
#   1) POLICY  -> which move is likely to come next (a probability for
#                 every possible move in our vocabulary)
#   2) VALUE   -> who is winning right now, from -1 (Black is winning)
#                 to +1 (White is winning)
#
# It's built the same way modern language models are built (a "GPT-style"
# transformer), except instead of reading words, it reads a sequence of
# chess moves. We reuse Hugging Face's battle-tested GPT2 building blocks
# (attention, positional understanding, etc.) so we don't have to
# hand-write and debug that low-level math ourselves.
# ─────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model

from config import ModelConfig


class ChessTransformer(nn.Module):
    """The neural network. Give it a game so far, get back move odds + an evaluation."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # This is the "reading and thinking" part of the brain — it turns
        # a sequence of move-ids into a rich internal understanding of
        # the position, the same way GPT2 turns words into understanding.
        backbone_settings = GPT2Config(
            vocab_size=cfg.vocab_size,
            n_positions=cfg.block_size,
            n_embd=cfg.n_embd,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            resid_pdrop=cfg.dropout,
            embd_pdrop=cfg.dropout,
            attn_pdrop=cfg.dropout,
            bos_token_id=cfg.bos_id,
            eos_token_id=cfg.eos_id,
        )
        # "sdpa" = PyTorch's fused attention: same answer as the plain version,
        # but much faster and lighter on a GPU. Old checkpoints load unchanged.
        backbone_settings._attn_implementation = "sdpa"
        self.backbone = GPT2Model(backbone_settings)

        # The "which move next" opinion — one score per possible move.
        self.policy_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # The "who's winning" opinion — squashed to a single number
        # between -1 and 1 with tanh.
        self.value_head = nn.Sequential(
            nn.Linear(cfg.n_embd, cfg.n_embd // 2),
            nn.GELU(),
            nn.Linear(cfg.n_embd // 2, 1),
            nn.Tanh(),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None, value_index: torch.Tensor = None):
        """
        input_ids: whole-number ids for each move played so far, shape (batch, moves_so_far)
        attention_mask: 1 for a real move, 0 for padding, same shape as input_ids
        value_index: (optional) which position in each game to judge "who's winning" at.
                     Training picks random positions; when it's left out we judge
                     the position after the last real move, like before.

        Returns:
            policy_logits: raw scores for "what's the next move" at every position, shape (batch, moves_so_far, vocab_size)
            value: a single -1..1 "who's winning" number per game in the batch, shape (batch,)
        """
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # (batch, moves_so_far, n_embd)

        policy_logits = self.policy_head(hidden_states)

        # For the value guess we only care about the model's understanding
        # AFTER the last real move — not after any padding — so we look up
        # exactly where each game's last real token sits.
        if value_index is not None:
            last_real_index = value_index
        elif attention_mask is not None:
            last_real_index = attention_mask.sum(dim=1).long() - 1
        else:
            last_real_index = torch.full(
                (hidden_states.size(0),), hidden_states.size(1) - 1,
                device=hidden_states.device, dtype=torch.long,
            )
        batch_index = torch.arange(hidden_states.size(0), device=hidden_states.device)
        last_hidden = hidden_states[batch_index, last_real_index]
        value = self.value_head(last_hidden).squeeze(-1)

        return policy_logits, value

    def num_parameters(self) -> int:
        # Counts every learnable number in the network — a rough "brain size" gauge.
        return sum(p.numel() for p in self.parameters())


def save_checkpoint(model: ChessTransformer, path: str, extra: dict = None):
    """Saves the model's learned numbers (weights) plus its config to a single file."""
    model = getattr(model, "_orig_mod", model)  # a torch.compile'd model keeps the real one inside
    # Copy every number to normal CPU memory first, so files saved on a GPU or TPU open anywhere.
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    payload = {"model_state": state, "config": dict(model.cfg.__dict__)}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device) -> ChessTransformer:
    """Rebuilds a model from a saved file, ready to play or keep training."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["config"])
    model = ChessTransformer(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model


if __name__ == "__main__":
    # A quick self-test: build a tiny fake batch and make sure shapes come out right.
    from config import MODEL_CFG, get_device

    device = get_device()
    model = ChessTransformer(MODEL_CFG).to(device)
    print(f"Model built on {device} with {model.num_parameters():,} parameters.")

    fake_moves = torch.randint(4, MODEL_CFG.vocab_size, (2, 10), device=device)  # 2 games, 10 moves each
    fake_mask = torch.ones_like(fake_moves)
    policy_logits, value = model(fake_moves, fake_mask)
    print("policy_logits shape:", tuple(policy_logits.shape))  # expect (2, 10, vocab_size)
    print("value shape:", tuple(value.shape))                  # expect (2,)
