import torch
import torch.nn.functional as F

from task_driven_sr.training.pilot_sequence_loss import _plate_ctc


def test_optional_separator_ctc_matches_full_vocabulary_likelihood_and_gradient():
    # Repeated letters exercise blank transitions. The extra class carries
    # probability even though it cannot occur on any accepted path.
    chars = {ch: i for i, ch in enumerate(["blank", "!", "A", "B", "1", "2", " ", "-", "·", ":"])}
    logits = torch.randn(2, 9, len(chars), generator=torch.Generator().manual_seed(7),
                         dtype=torch.float64, requires_grad=True)
    labels = ["AAAB1", "BAB2"]
    actual = _plate_ctc(logits, labels, [True, False], chars)

    full_log_probs = logits.log_softmax(-1).transpose(0, 1)
    expected = []
    for row, spellings in enumerate([["AAAB1", "AAA-B1", "AAA B1", "AAA·B1", "AAA:B1"], ["BAB2"]]):
        nlls = []
        for text in spellings:
            target = torch.tensor([chars[c] for c in text])
            nlls.append(F.ctc_loss(full_log_probs[:, row:row+1], target, [9], [len(text)], reduction="sum"))
        expected.append(-torch.logsumexp(-torch.stack(nlls), 0) / len(labels[row]))
    reference = torch.stack(expected).mean()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(reference, logits)[0])
