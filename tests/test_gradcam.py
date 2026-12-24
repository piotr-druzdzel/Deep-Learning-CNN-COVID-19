from __future__ import annotations

import torch

from covid_cxr import gradcam, models


def test_the_map_has_the_size_of_the_input_and_values_between_zero_and_one() -> None:
    torch.manual_seed(0)
    model = models.build("resnet18", pretrained=False)
    inputs = torch.rand(2, 3, 64, 64)

    maps = gradcam.grad_cam(model, models.last_convolution(model), inputs)

    assert maps.shape == (2, 64, 64)
    assert maps.min() >= 0
    assert maps.max() <= 1 + 1e-6


def test_the_opposite_question_gives_another_map() -> None:
    torch.manual_seed(0)
    model = models.build("small_cnn")
    inputs = torch.rand(1, 3, 150, 150)
    layer = models.last_convolution(model)

    raised = gradcam.grad_cam(model, layer, inputs, towards=1.0)
    lowered = gradcam.grad_cam(model, layer, inputs, towards=-1.0)

    assert raised.shape == lowered.shape == (1, 150, 150)
    assert not (raised == lowered).all()


def test_no_hook_is_left_behind() -> None:
    model = models.build("small_cnn")
    layer = models.last_convolution(model)

    gradcam.grad_cam(model, layer, torch.rand(1, 3, 150, 150))

    assert len(layer._forward_hooks) == 0
