import torch

from tinylm.model import TransformerLM


def test_fused_attention_matches_reference():
    torch.manual_seed(0)
    reference = TransformerLM(100, 32, 64, 2, 4, 128, fused_attention=False)
    fused = TransformerLM(100, 32, 64, 2, 4, 128, fused_attention=True)
    fused.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 100, (3, 32))
    torch.testing.assert_close(fused(tokens), reference(tokens), atol=1e-5, rtol=1e-5)
