import torch

from mesh_regressor_package import MeshRegressor


def test_forward_backward_and_shape():
    model = MeshRegressor()
    joint_tokens = torch.randn(2, 21, 256, requires_grad=True)
    vertices = model(joint_tokens)
    assert vertices.shape == (2, 778, 3)
    vertices.sum().backward()
    assert joint_tokens.grad is not None
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_checkpoint_loading():
    torch.manual_seed(7)
    source_model = MeshRegressor().eval()
    checkpoint = {
        "state_dict": {
            f"mesh_head.{key}": value
            for key, value in source_model.state_dict().items()
        }
    }
    loaded_model = MeshRegressor().eval()
    loaded_model.load_from_checkpoint(checkpoint)
    joint_tokens = torch.randn(2, 21, 256)
    with torch.no_grad():
        expected = source_model(joint_tokens)
        actual = loaded_model(joint_tokens)
    assert torch.allclose(actual, expected)
