from pathlib import Path

import numpy as np
import pytest
import torch


def test_frozen_fastplate_matches_native_probabilities_and_padded_loss():
    """Protect the ONNX-to-Torch weight mapping and the gradient into SR pixels."""
    from task_driven_sr.training.fastplate_loss import FastPlateLoss

    checkpoints = Path(__file__).resolve().parents[1] / "checkpoints"
    model = checkpoints / "fastplate/cct-s-v1-global-model/cct_s_v1_global.onnx"
    if not model.is_file():
        pytest.skip("Install the optional v1 FastPlate checkpoint for the ONNX parity test")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    pixels = np.random.default_rng(17).integers(0, 256, (2, 64, 128, 3), dtype=np.uint8)
    expected = session.run(None, {"input": pixels})[0]
    sr = (torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255).requires_grad_()
    teacher = FastPlateLoss(checkpoints)
    with torch.no_grad():
        probabilities = teacher.logits(sr).softmax(-1)
    np.testing.assert_allclose(probabilities.numpy(), expected, rtol=2e-4, atol=2e-5)

    # Include all nine slots for both Brazilian and other Latin-alphabet plates.
    targets = [[10, 11, 12, 1, 2, 3, 4, 36, 36], [10, 11, 1, 2, 3, 4, 12, 13, 36]]
    expected_ce = -np.log(np.take_along_axis(expected, np.array(targets)[..., None], axis=2)).mean()
    loss = teacher(sr, ["ABC1234", "AB1234CD"], [True, False])
    assert loss.item() == pytest.approx(float(expected_ce), abs=2e-5)
    loss.backward()
    assert torch.isfinite(sr.grad).all() and (sr.grad.abs().sum((1, 2, 3)) > 0).all()
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())
