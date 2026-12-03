"""Fused linear + cross-entropy in Helion, without the [tokens, vocab] logits.

loss = mean over non-ignored tokens of cross_entropy(x @ weight.T, targets),
the same as transformers' ForCausalLMLoss after the shift (shifting is the
caller's job). x is [N, H], weight is [V, H] (nn.Linear layout, no bias),
targets is [N] int64 with ignore_index for tokens that don't count.

Three kernels, all of which compute logits one [tile_n, tile_v] block at a
time from x and weight and never write a logits block to global memory:

- forward: per token tile, loop over vocab tiles with an online logsumexp
  (running max and running sum, as in FlashAttention) and pick out the target
  logit. Saves only lse [N] for the backward.
- grad_x: per token tile, loop over vocab tiles, recompute the logits block,
  turn it into softmax - onehot with the saved lse, multiply by weight.
- grad_weight: per vocab tile, loop over token tiles, same recompute, multiply
  the transpose by x.

The two backward kernels each own the rows they write (token rows for grad_x,
vocab rows for grad_weight), so neither needs atomics. The price is computing
every logits block three times: once in the forward, once in each backward.

All matmuls take fp16 (or bf16) inputs and accumulate in fp32; the softmax math
is fp32. docs/memory-model.md has the memory and FLOP counts.

Helion API used, read in helion 1.6.0: hl.tile, hl.zeros, hl.full, hl.dot
(language/loops.py, creation_ops.py, matmul_ops.py), tile.index
(language/tile_interface.py, tile_ops.py).

Partial tiles need no masks in this file. Helion masks every load past the
end of a dimension to 0 (tl.load(..., other=0)), and before each reduction it
replaces the padded lanes with the reduction's identity: -inf for amax, 0 for
sum (_mask_to in _compiler/node_masking.py; visible in the generated Triton).
So padded vocab columns never enter the logsumexp. In the backward they do get
a nonzero softmax value, but it is multiplied by a padded weight row (0) for
grad_x, and lands in a padded grad_weight row that is never stored. Padded
token rows are the same with x in place of weight. Padded rows do compute
-inf - (-inf) = nan in the forward's rescale; they are never stored.
"""

from __future__ import annotations

import helion
import helion.language as hl
import torch

IGNORE_INDEX = -100


# Memory kept: loss [N] and lse [N] in fp32, 8 bytes per token. Each program
# holds a [tile_n, tile_v] fp32 logits block and three [tile_n] running values
# in registers.
@helion.kernel()
def ce_forward(
    x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n, h = x.size()
    v = weight.size(0)
    loss = torch.empty([n], dtype=torch.float32, device=x.device)
    lse = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        t = targets[tile_n]
        running_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
        running_sum = hl.zeros([tile_n], dtype=torch.float32)
        target_logit = hl.zeros([tile_n], dtype=torch.float32)
        for tile_v in hl.tile(v):
            logits = hl.zeros([tile_n, tile_v], dtype=torch.float32)
            for tile_h in hl.tile(h):
                logits = hl.dot(x[tile_n, tile_h], weight[tile_v, tile_h].T, acc=logits)
            # Online logsumexp: rescale the old sum to the new max before adding.
            new_max = torch.maximum(running_max, torch.amax(logits, dim=1))
            running_sum = running_sum * torch.exp(running_max - new_max) + torch.sum(
                torch.exp(logits - new_max[:, None]), dim=1
            )
            running_max = new_max
            # At most one column in the whole row matches; ignore_index never does.
            is_target = tile_v.index[None, :] == t[:, None]
            target_logit = target_logit + torch.sum(
                torch.where(is_target, logits, 0.0), dim=1
            )
        row_lse = running_max + torch.log(running_sum)
        lse[tile_n] = row_lse
        loss[tile_n] = torch.where(t != ignore_index, row_lse - target_logit, 0.0)
    return loss, lse


# Memory kept: the fp32 result [N, H]. Each program owns tile_n rows of it and
# adds one vocab tile's contribution at a time, reading and writing those rows
# in global memory (no other program touches them, so no atomics).
# Re-reading rows stored during the previous vocab tile is a read-after-write
# between threads of one program. Helion adds a barrier only when a load
# follows a store in the same loop body (mark_intra_loop_raw_barriers in
# _compiler/loop_dependency_checker.py), not across iterations as here. What
# orders them is the barrier Triton places around the next logits matmul's
# shared-memory staging. The same holds for ce_grad_weight.
@helion.kernel()
def ce_grad_x(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    n, h = x.size()
    v = weight.size(0)
    grad_x = torch.zeros([n, h], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        t = targets[tile_n]
        row_lse = lse[tile_n]
        for tile_v in hl.tile(v):
            logits = hl.zeros([tile_n, tile_v], dtype=torch.float32)
            for tile_h in hl.tile(h):
                logits = hl.dot(x[tile_n, tile_h], weight[tile_v, tile_h].T, acc=logits)
            # d(loss_row)/d(logits) = softmax - onehot. Unscaled: the wrapper
            # multiplies by grad_output / num_valid once at the end, so the fp16
            # cast below doesn't flush tiny p * (1 / num_valid) values to zero.
            probs = torch.exp(logits - row_lse[:, None])
            is_target = tile_v.index[None, :] == t[:, None]
            dlogits = torch.where(is_target, probs - 1.0, probs)
            dlogits = torch.where(t[:, None] != ignore_index, dlogits, 0.0)
            # fp16 operands for the tensor cores, as in PyTorch's own backward,
            # where the grad of the fp32 upcast is cast back to fp16.
            dlogits = dlogits.to(x.dtype)
            for tile_h in hl.tile(h):
                grad_x[tile_n, tile_h] = hl.dot(
                    dlogits, weight[tile_v, tile_h], acc=grad_x[tile_n, tile_h]
                )
    return grad_x


# Memory kept: the fp32 result [V, H], the largest buffer of the three kernels
# (0.93 GB for Qwen2.5's 151936 x 1536). Each program owns tile_v rows of it.
# ponytail: fp32 accumulator in global memory; accumulating straight into fp16
# would save V * H * 4 bytes but round on every token tile.
@helion.kernel()
def ce_grad_weight(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    n, h = x.size()
    v = weight.size(0)
    grad_weight = torch.zeros([v, h], dtype=torch.float32, device=x.device)
    for tile_v in hl.tile(v):
        for tile_n in hl.tile(n):
            t = targets[tile_n]
            row_lse = lse[tile_n]
            logits = hl.zeros([tile_n, tile_v], dtype=torch.float32)
            for tile_h in hl.tile(h):
                logits = hl.dot(x[tile_n, tile_h], weight[tile_v, tile_h].T, acc=logits)
            probs = torch.exp(logits - row_lse[:, None])
            is_target = tile_v.index[None, :] == t[:, None]
            dlogits = torch.where(is_target, probs - 1.0, probs)
            dlogits = torch.where(t[:, None] != ignore_index, dlogits, 0.0)
            dlogits = dlogits.to(x.dtype)
            for tile_h in hl.tile(h):
                grad_weight[tile_v, tile_h] = hl.dot(
                    dlogits.T, x[tile_n, tile_h], acc=grad_weight[tile_v, tile_h]
                )
    return grad_weight


class FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, targets, ignore_index):
        loss, lse = ce_forward(x, weight, targets, ignore_index)
        # All tokens ignored gives 0 / 0 = nan, as F.cross_entropy does.
        num_valid = (targets != ignore_index).sum()
        ctx.save_for_backward(x, weight, targets, lse, num_valid)
        ctx.ignore_index = ignore_index
        return loss.sum() / num_valid

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, targets, lse, num_valid = ctx.saved_tensors
        scale = grad_output / num_valid
        grad_x = grad_weight = None
        # In-place scale, then one cast: the fp32 buffer and the fp16 result
        # are the only two copies alive.
        if ctx.needs_input_grad[0]:
            grad_x = ce_grad_x(x, weight, targets, lse, ctx.ignore_index)
            grad_x = grad_x.mul_(scale).to(x.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = ce_grad_weight(x, weight, targets, lse, ctx.ignore_index)
            grad_weight = grad_weight.mul_(scale).to(weight.dtype)
        return grad_x, grad_weight, None, None


def fused_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Mean cross-entropy of x @ weight.T against targets, over non-ignored tokens."""
    return FusedLinearCrossEntropy.apply(x, weight, targets, ignore_index)
