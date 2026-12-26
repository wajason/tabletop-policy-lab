"""scripts/cp/train_ema.py: batches in parts, and the average after an interruption."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))


@pytest.fixture(scope="module")
def te():
    argv, sys.argv = sys.argv, ["train_ema.py"]
    try:
        import train_ema
    finally:
        sys.argv = argv
    return train_ema


class Policy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.GroupNorm(1, 7), torch.nn.ReLU(), torch.nn.Linear(7, 3))
        self.sizes = []

    def forward(self, batch):
        self.sizes.append(len(batch["action"]))
        loss = (self.net(batch["x"]) - batch["action"]).square().mean()
        return loss, {"mse": loss.item()}


class Aux:
    def __init__(self, n: int) -> None:
        self.targets, self.view = torch.arange(n), (torch.arange(n), torch.arange(n) * 2)


@pytest.mark.parametrize("n", [32, 30, 8, 5])
def test_parts_give_the_gradient_and_loss_of_the_whole_batch(te, n):
    torch.manual_seed(0)
    whole = Policy().double()
    parts = Policy().double()
    parts.load_state_dict(whole.state_dict())
    batch = {"x": torch.randn(n, 5).double(), "action": torch.randn(n, 3).double(), "task": ["t"] * n, "name": "one"}
    aux = Aux(n)
    te.in_parts(parts, 8, aux)
    loss, info = whole(batch)
    loss.backward()
    loss2, info2 = parts(batch)
    loss2.backward()
    assert loss2.item() == pytest.approx(loss.item(), abs=1e-12)
    assert info2["mse"] == pytest.approx(info["mse"], abs=1e-12)
    assert max(parts.sizes) <= 8 and sum(parts.sizes) == n
    for a, b in zip(whole.parameters(), parts.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-12)
    assert len(aux.targets) == n and len(aux.view[1]) == n  # the whole batch's positions are back


@pytest.mark.parametrize("size", [16, 5, 1])
def test_encoder_parts_give_the_same_features_and_gradients(te, size):
    torch.manual_seed(1)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, 2), torch.nn.GroupNorm(2, 8), torch.nn.ReLU(), torch.nn.Conv2d(8, 4, 3)).double()
    x = torch.randn(16, 3, 24, 32).double()
    target = net(x)
    target.square().mean().backward()
    want = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    calls = []

    def run(part):
        calls.append(len(part))
        return net(part)

    got = te.recompute_in_parts(run, size)(x)
    got.square().mean().backward()
    assert torch.allclose(got, target, atol=1e-12) and max(calls) <= size and sum(calls) == 2 * len(x)
    for a, p in zip(want, net.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-12)
    with torch.no_grad():
        assert torch.allclose(te.recompute_in_parts(run, size)(x), target, atol=1e-12)


def test_evaluation_is_not_split(te):
    policy = Policy()
    te.in_parts(policy, 8)
    policy.eval()
    policy({"x": torch.randn(32, 5), "action": torch.randn(32, 3)})
    assert policy.sizes == [32]


def test_resume_continues_the_average(te, tmp_path):
    from safetensors.torch import save_file

    folder = tmp_path / "checkpoints" / "005000"
    (folder / "training_state").mkdir(parents=True)
    (folder / "pretrained_model").mkdir()
    average, raw = Policy(), Policy()
    save_file(dict(raw.named_parameters()), str(folder / "training_state" / "raw_model.safetensors"))
    expected = {k: p.detach().clone() for k, p in average.named_parameters()}
    (tmp_path / "checkpoints" / "last").symlink_to(folder)
    te._restore_raw(tmp_path / "checkpoints" / "last" / "pretrained_model", average)
    assert te._ema.step == 5000
    for k, p in average.named_parameters():
        assert torch.equal(p, raw.state_dict()[k]) and torch.equal(te._ema.shadow[k], expected[k])
    te._ema = None


def test_resume_restores_the_auxiliary_heads(te, tmp_path):
    import types

    from safetensors.torch import save_file

    def aux():
        head = torch.nn.Linear(3, 2)
        return types.SimpleNamespace(head=head, optimizer=torch.optim.AdamW(head.parameters()))

    old, new = aux(), aux()
    old.head(torch.randn(4, 3)).sum().backward()
    old.optimizer.step()
    state = tmp_path / "training_state"
    state.mkdir()
    save_file(old.head.state_dict(), str(state / "aux_head.safetensors"))
    te._restore_aux(tmp_path / "pretrained_model", new)  # a checkpoint without the optimizer
    assert torch.equal(new.head.weight, old.head.weight) and not new.optimizer.state_dict()["state"]
    torch.save(old.optimizer.state_dict(), state / "aux_optimizer.pt")
    te._restore_aux(tmp_path / "pretrained_model", new)
    assert torch.equal(new.optimizer.state_dict()["state"][0]["exp_avg"], old.optimizer.state_dict()["state"][0]["exp_avg"])


@pytest.mark.parametrize("keep", [False, True])
def test_compiled_policy_with_recomputed_encoders_has_the_same_gradients(te, monkeypatch, keep):
    """The wiring in _compile: two encoders and a U-Net, as in LeRobot's Diffusion Policy."""
    import types

    def policy():
        torch.manual_seed(3)
        enc = torch.nn.ModuleList(torch.nn.ModuleDict({"backbone": torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.GroupNorm(2, 4), torch.nn.ReLU())}) for _ in range(2))
        for e in enc:
            object.__setattr__(e, "backbone", e["backbone"])
        return types.SimpleNamespace(diffusion=types.SimpleNamespace(rgb_encoder=enc, unet=torch.nn.Linear(8, 2)))

    monkeypatch.setattr(torch.nn.Module, "compile", lambda self: setattr(self, "_compiled_call_impl", self._call_impl))
    monkeypatch.setattr(te, "KEEP_LAST", keep)
    x = torch.randn(6, 2, 3, 9, 9, generator=torch.Generator().manual_seed(0))
    grads, seen = [], []
    for parts in (0, 4):
        monkeypatch.setattr(te, "ENC_PARTS", parts)
        p = policy()
        te._compile(p)
        for i, e in enumerate(p.diffusion.rgb_encoder):
            e.backbone[0].register_forward_hook(lambda _m, inp, _o, i=i, parts=parts: seen.append((parts, i, len(inp[0]))))
        f = torch.cat([e.backbone(x[:, i]).mean(dim=(-2, -1)) for i, e in enumerate(p.diffusion.rgb_encoder)], dim=1)
        p.diffusion.unet(f).square().mean().backward()
        grads.append([q.grad for m in (*[e.backbone for e in p.diffusion.rgb_encoder], p.diffusion.unet) for q in m.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6)
    calls = {i: sorted(n for parts, j, n in seen if parts == 4 and j == i) for i in (0, 1)}
    assert calls == {0: [2, 2, 4, 4], 1: [6] if keep else [2, 2, 4, 4]}  # recomputed encoders run every part twice
