"""Evaluate a PHOTON checkpoint on a fixed WikiText trajectory and free rollout."""
import argparse
import json

import torch
import torch.nn.functional as F

from data.stream_dataset import ShardStreamLoader
from inference.recgen import recgen_generate, recgen_prefill
from openphoton import load_openphoton


def hiergen_logits(model, ids):
    # Right filler completes the final packed block. The causal forward
    # excludes it from the logits at the last real token.
    block = model.cfg.C1 * model.cfg.C2
    length = ids.shape[1]
    padded = F.pad(ids, (0, (-length) % block))
    return model(padded)[0, length - 1].float()


@torch.inference_mode()
def compare(model, tokenizer, row, prompt_len, new_tokens):
    prompt = row[:, :prompt_len]
    score = recgen_prefill(model, prompt)
    steps = []
    for offset in range(new_tokens):
        end = prompt_len + offset
        prefix = row[:, :end]
        target = row[0, end]
        hier = hiergen_logits(model, prefix).log_softmax(dim=-1)
        rec = score(prefix).float().log_softmax(dim=-1)
        steps.append(dict(
            offset=offset, hiergen_nll=-hier[target].item(), recgen_nll=-rec[target].item(),
            kl_hiergen_to_recgen=(hier.exp() * (hier - rec)).sum().item(),
            top1_agreement=bool(hier.argmax() == rec.argmax()),
        ))

    hier_ids = prompt
    for _ in range(new_tokens):
        token = hiergen_logits(model, hier_ids).argmax().view(1, 1)
        hier_ids = torch.cat((hier_ids, token), dim=1)
    rec_ids = recgen_generate(model, prompt, max_new_tokens=new_tokens)
    return dict(prompt_ids=prompt[0].tolist(), prompt=tokenizer.decode(prompt[0]),
                fixed_trajectory=steps,
                hiergen_greedy_ids=hier_ids[0, prompt_len:].tolist(),
                recgen_greedy_ids=rec_ids[0, prompt_len:].tolist(),
                hiergen_greedy=tokenizer.decode(hier_ids[0, prompt_len:]),
                recgen_greedy=tokenizer.decode(rec_ids[0, prompt_len:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("validation_shards")
    args = parser.parse_args()
    bundle = load_openphoton(args.checkpoint, device="cuda")
    row = ShardStreamLoader(args.validation_shards, batch_size=1).next_batch().to("cuda")
    print(json.dumps(compare(bundle.model, bundle.tokenizer, row, 32, 32), indent=2))


if __name__ == "__main__":
    main()
