"""Numeric tests for the new reconstruction targets."""
import pytest
import torch
import torch.nn.functional as F

from train.s2_loss import l_s2
from train.s3_loss import l_s3, paper_reconstruction_loss


@pytest.mark.parametrize("stage", ("s2", "s3"))
def test_chunk_space_compares_against_encoder_input(stage):
    observed = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    encoded = torch.tensor([[[0.0, 1.0]]], requires_grad=True)
    reconstructed = torch.tensor([[[0.8, 0.6]]], requires_grad=True)
    mid = dict(a2=observed, h1_hat=reconstructed, h2=encoded, h1=observed,
               h0_hat=reconstructed)
    identity = torch.nn.Identity()
    if stage == "s2":
        _, parts = l_s2(mid, reconstructed.detach(), identity, rec_in_chunk_space=True)
    else:
        ids = torch.zeros((1, 1), dtype=torch.long)
        logits = torch.zeros(1, 1, 3)
        _, parts = l_s3(logits, logits, mid, identity, ids, rec_in_chunk_space=True)

    torch.testing.assert_close(parts["rec_B"], torch.tensor(0.2))
    parts["rec_B"].backward()
    assert reconstructed.grad is not None
    assert observed.grad is None
    assert encoded.grad is None


def test_paper_rec_adds_token_and_bottleneck_cosine_distances():
    torch.manual_seed(0)
    mid = {
        "h0": torch.randn(2, 4, 3, requires_grad=True),
        "h0_hat": torch.randn(2, 4, 3, requires_grad=True),
        "h1": torch.randn(2, 2, 3, requires_grad=True),
        "h1_hat": torch.randn(2, 2, 3, requires_grad=True),
    }
    expected = 2 - F.cosine_similarity(mid["h0_hat"], mid["h0"], dim=-1).mean()
    expected -= F.cosine_similarity(mid["h1_hat"], mid["h1"], dim=-1).mean()
    loss = paper_reconstruction_loss(mid)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(value.grad is not None for value in mid.values())
