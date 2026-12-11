"""Quick unit tests: E1's loss calls agree with tgjepa/models/ssl.py and with manual formulas."""
import torch
import torch.nn.functional as F

from tgjepa.models import ssl
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1  # noqa: E402


def test_losses():
    torch.manual_seed(0)
    B, D = 64, e1.D
    pred = torch.randn(B, 1, D)
    y = F.normalize(torch.randn(B, D), dim=-1)
    ids = torch.randint(0, 20, (B,))  # many repeats -> exercises false-negative masking
    valid = torch.ones(B, 1, dtype=torch.bool)
    # JEPA
    a = e1.arm_loss("jepa", pred, y, ids)
    b = ssl.cosine_loss(pred, y.unsqueeze(1), valid)
    m = (1 - F.cosine_similarity(pred[:, 0], y, dim=-1)).mean()
    assert torch.allclose(a, b) and torch.allclose(a, m), (a, b, m)
    # CPC, manual masked InfoNCE
    a = e1.arm_loss("cpc", pred, y, ids)
    b = ssl.infonce_loss(pred, y.unsqueeze(1), valid, ids.unsqueeze(1), temperature=0.1)
    p = F.normalize(pred[:, 0], dim=-1)
    logits = p @ y.t() / 0.1
    tot = 0.0
    for i in range(B):
        keep = (ids != ids[i]) | (torch.arange(B) == i)
        tot += -(logits[i, i] - torch.logsumexp(logits[i, keep], 0))
    m = tot / B
    assert torch.allclose(a, b) and torch.allclose(a, m, atol=1e-5), (a, b, m)
    # WTA with one head == cosine loss; with several heads == 1 - max cos
    assert torch.allclose(e1.wta_loss(pred, y), ssl.cosine_loss(pred, y.unsqueeze(1), valid))
    ph = torch.randn(B, 8, D)
    cos = F.cosine_similarity(ph, y.unsqueeze(1), dim=-1)
    assert torch.allclose(e1.wta_loss(ph, y), (1 - cos.max(1).values).mean())
    # WTA gradient reaches only the winning head
    ph.requires_grad_(True)
    e1.wta_loss(ph, y).backward()
    nz = (ph.grad.abs().sum(-1) > 0).sum(1)
    assert (nz == 1).all()


def test_mrr_and_negatives():
    pos = torch.tensor([1.0, 0.5, 0.2])
    neg = torch.tensor([[0.0, 0.1], [0.6, 0.5], [0.3, 0.4]])
    # ranks 1, 1+1+0.5=2.5, 3
    assert abs(e1.mrr(pos, neg) - (1 + 1 / 2.5 + 1 / 3) / 3) < 1e-6
    g = torch.Generator().manual_seed(0)
    y, sets = e1.make_world("iid", 8, g)
    c, pos = e1.sample(sets, 200, g)
    assert all(int(pos[i]) in sets[c[i]].tolist() for i in range(200))
    nf = e1.draw_negatives(sets, c, pos, True, g)
    nu = e1.draw_negatives(sets, c, pos, False, g)
    for i in range(200):
        s = set(sets[c[i]].tolist())
        assert not (set(nf[i].tolist()) & s)
        assert int(pos[i]) not in nu[i].tolist()
        assert len(set(nf[i].tolist())) == e1.N_NEG
    # sets have distinct members
    assert all(len(set(r.tolist())) == 8 for r in sets)


if __name__ == "__main__":
    test_losses()
    test_mrr_and_negatives()
    print("all tests passed")
