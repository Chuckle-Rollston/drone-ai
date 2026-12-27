import torch
from dronerl.student import ActionRefinement, CountStudent


def test_refinement_is_identity_and_learns():
    torch.manual_seed(1)
    layer = ActionRefinement()
    x = torch.randn(5, 4)
    assert torch.equal(layer(x), x)
    (layer(x) - 1).square().mean().backward()
    assert layer.output.weight.grad.abs().sum() > 0


def test_cloned_head_preserves_actions_and_hidden_state():
    torch.manual_seed(2)
    old = CountStudent(hidden=16, feat=16, d=8)
    new = CountStudent(hidden=16, feat=16, d=8, action_refinement=True)
    result = new.load_state_dict(old.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert len(result.missing_keys) == 4
    x = torch.randn(3, 80)
    assert torch.equal(old.head(x), new.head(x))
    assert new.hp['cam'] and new.hp['action_refinement']
