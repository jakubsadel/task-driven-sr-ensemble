import pytest
import torch

from task_driven_sr.training.schedules import StableDecayLR


def _optimizer():
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)


def _train(scheduler, optimizer, epochs):
    """LR of each epoch, stepping once per epoch after it as SR-Forge does."""
    rates = []
    for _ in range(epochs):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return rates


def test_stable_decay_matches_the_tested_cooldown_from_epoch_80():
    optimizer = _optimizer()
    rates = _train(StableDecayLR(optimizer, stable_epochs=80, total_epochs=100, final_lr=1e-6), optimizer, 100)
    # The cooldown test (W&B c3ljq9h6): LinearLR from 1e-4 at epoch 81 to 1e-6 at epoch 100.
    assert rates[:81] == [1e-4] * 81
    assert rates[80:] == pytest.approx([1e-4 * (1 - 0.99 * k / 19) for k in range(20)], rel=1e-12)
    assert rates[-1] == pytest.approx(1e-6)


def test_stable_decay_resumes_mid_decay_like_an_uninterrupted_run():
    optimizer = _optimizer()
    scheduler = StableDecayLR(optimizer, stable_epochs=80, total_epochs=100, final_lr=1e-6)
    uninterrupted = _train(scheduler, optimizer, 100)

    optimizer = _optimizer()
    scheduler = StableDecayLR(optimizer, stable_epochs=80, total_epochs=100, final_lr=1e-6)
    _train(scheduler, optimizer, 85)
    optimizer_state, scheduler_state = optimizer.state_dict(), scheduler.state_dict()
    # As train.py resumes: build the schedule on a fresh optimizer, then load both states.
    resumed_optimizer = _optimizer()
    resumed = StableDecayLR(resumed_optimizer, stable_epochs=80, total_epochs=100, final_lr=1e-6)
    resumed_optimizer.load_state_dict(optimizer_state)
    resumed.load_state_dict(scheduler_state)
    assert _train(resumed, resumed_optimizer, 15) == pytest.approx(uninterrupted[85:], rel=1e-12)


def test_branch_from_the_stable_phase_follows_its_own_config():
    # The control budget hatch: continue from the state after epoch 80 with 3 more stable epochs.
    optimizer = _optimizer()
    scheduler = StableDecayLR(optimizer, stable_epochs=80, total_epochs=100, final_lr=1e-6)
    _train(scheduler, optimizer, 80)
    optimizer_state, scheduler_state = optimizer.state_dict(), scheduler.state_dict()
    branch_optimizer = _optimizer()
    branch = StableDecayLR(branch_optimizer, stable_epochs=83, total_epochs=103, final_lr=1e-6)
    branch_optimizer.load_state_dict(optimizer_state)
    branch.load_state_dict(scheduler_state)
    rates = _train(branch, branch_optimizer, 23)
    assert rates[:4] == [1e-4] * 4  # epochs 81-84
    assert rates[3:] == pytest.approx([1e-4 * (1 - 0.99 * k / 19) for k in range(20)], rel=1e-12)


def test_stable_decay_rejects_a_decay_without_room():
    with pytest.raises(ValueError):
        StableDecayLR(_optimizer(), stable_epochs=99, total_epochs=100)
