"""Measure the stock teacher and the unchanged S1 objective on WikiText-103."""
import argparse
import json
import math
import subprocess
import time
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from configs.s1 import S1Config
from data.stream_dataset import ShardStreamLoader
from data.tokenize_shard import pack_texts_to_shards
from photon.config import PhotonConfig
from photon.pretrained import MODEL_ID, MODEL_REVISION, load_tokenizer
from photon.surgery import build_photon_from_stock
from train import train_s1

DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
UPSTREAM_SHA = "30dd1651ff537374c841f1f5f6f902061d14d91c"


def articles(path):
    lines = []
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        for value in batch.column(0):
            line = value.as_py()
            if line.startswith(" = ") and not line.startswith(" = ="):
                if lines:
                    yield "".join(lines)
                lines = []
            if line.strip():
                lines.append(line + "\n")
    if lines:
        yield "".join(lines)


@torch.inference_mode()
def evaluate(forward, batches):
    nll = 0.0
    count = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    forward_seconds = 0.0
    for ids in batches:
        ids = ids.to("cuda")
        torch.cuda.synchronize()
        tick = time.perf_counter()
        logits = forward(ids)
        torch.cuda.synchronize()
        forward_seconds += time.perf_counter() - tick
        nll += F.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                               ids[:, 1:].flatten(), reduction="sum").item()
        count += ids[:, 1:].numel()
    elapsed = time.perf_counter() - start
    return dict(ppl=math.exp(nll / count), mean_nll=nll / count, scored_tokens=count,
                elapsed_seconds=elapsed, forward_seconds=forward_seconds,
                input_tokens_per_forward_second=sum(ids.numel() for ids in batches) / forward_seconds)


@torch.inference_mode()
def probe(state, tokenizer, prompt):
    teacher = state.teacher.model
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
    logits = teacher(ids, use_cache=False).logits
    values, indices = logits[0, -1].float().topk(5)
    continuation = teacher.generate(ids, do_sample=False, max_new_tokens=24)
    bypass = build_photon_from_stock(teacher, PhotonConfig(
        C1=1, C2=1, R1=1, R2=1, bypass=True, dtype="bfloat16")).to("cuda")
    teacher.set_attn_implementation("eager")
    reference = teacher(ids, use_cache=False).logits
    actual = bypass(ids)
    teacher.set_attn_implementation("sdpa")
    return dict(prompt=prompt,
                top5=[dict(id=i, token=tokenizer.decode([i]), logit=v)
                      for i, v in zip(indices.tolist(), values.tolist())],
                greedy_ids=continuation[0, ids.shape[1]:].tolist(),
                greedy=tokenizer.decode(continuation[0, ids.shape[1]:]),
                bypass_bf16_eager_max_abs=(reference - actual).abs().max().item(),
                bypass_bf16_eager_top1_agreement=(reference.argmax(-1) == actual.argmax(-1)).float().mean().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Pinned WikiText-103 raw Parquet directory")
    parser.add_argument("output", type=Path, help="New directory for shards, metrics, and checkpoint")
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least two to exercise resume")
    args.output.mkdir(parents=True)
    cfg = S1Config(micro_batch_size=2, seq_len=2048, shard_dir=str(args.output / "train"))
    tokens_per_step = cfg.micro_batch_size * cfg.seq_len
    cfg.total_tokens = args.steps * tokens_per_step
    tokenizer = load_tokenizer()

    # Use a fixed prefix of train articles and all validation articles.
    train_articles = articles(args.dataset / "train-00000-of-00002.parquet")
    train_stats = pack_texts_to_shards(
        islice(train_articles, 3500), tokenizer, cfg.shard_dir, cfg.seq_len, 262144,
        f"Salesforce/wikitext@{DATASET_REVISION}/wikitext-103-raw-v1/train")
    if train_stats["total_tokens"] < cfg.total_tokens:
        raise ValueError(f"Insufficient unique train tokens: {train_stats}")
    validation_dir = args.output / "validation"
    validation_stats = pack_texts_to_shards(
        articles(args.dataset / "validation-00000-of-00001.parquet"),
        tokenizer, str(validation_dir), cfg.seq_len, 262144,
        f"Salesforce/wikitext@{DATASET_REVISION}/wikitext-103-raw-v1/validation")
    loader = ShardStreamLoader(str(validation_dir), batch_size=1)
    validation = [loader.next_batch() for _ in range(validation_stats["total_rows"])]

    torch.manual_seed(0)
    state, optimizer = train_s1.build_state(cfg)
    path = str(args.output / "s1.pt")
    with (args.output / "metrics.jsonl").open("w", buffering=1) as log:
        def record(**row):
            line = json.dumps(row, allow_nan=False)
            print(line, file=log)
            print(line, flush=True)

        record(experiment_id="phase0-wikitext-s1", status="started",
               repository_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               working_tree_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
               upstream_commit_sha=UPSTREAM_SHA, teacher_model=MODEL_ID,
               teacher_model_revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
               dataset_revision=DATASET_REVISION, seed=0, dataset_order="parquet row order",
               precision=cfg.photon.dtype, architecture_config=vars(cfg.photon), optimizer=optimizer,
               scheduler=None, learning_rate=cfg.lr, loss_config=cfg.group_weights,
               pool_mode=cfg.pool_mode, micro_batch=cfg.micro_batch_size,
               effective_batch=cfg.micro_batch_size, seq_len=cfg.seq_len,
               planned_tokens=cfg.total_tokens, train=train_stats, validation=validation_stats,
               checkpoint_path=path)
        record(teacher_metrics=evaluate(state.teacher.logits, validation),
               teacher_probe=probe(state, tokenizer, "The capital of France is"))
        state.photon.eval()
        record(step=0, student_metrics=evaluate(state.photon, validation))
        state.photon.train()

        training_seconds = 0.0
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, args.steps + 1):
            start = time.perf_counter()
            losses = train_s1.train_step(state)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            training_seconds += elapsed
            record(step=step, consumed_tokens=step * tokens_per_step,
                   elapsed_seconds=elapsed, tokens_per_second=tokens_per_step / elapsed,
                   train_loss_components=losses, peak_vram_allocated=torch.cuda.max_memory_allocated(),
                   peak_vram_reserved=torch.cuda.max_memory_reserved())
            if step == args.steps // 2:
                train_s1.checkpoint(state, path)
                saved_position = (state.loader.shard_idx, state.loader.offset)
                del state
                torch.cuda.empty_cache()
                state, _ = train_s1.resume(cfg, path)
                assert saved_position == (state.loader.shard_idx, state.loader.offset)
                record(step=step, status="resumed", dataloader_position=saved_position)

        train_s1.checkpoint(state, path)
        state.photon.eval()
        record(status="complete", optimizer_steps=args.steps, consumed_tokens=cfg.total_tokens,
               unique_tokens=cfg.total_tokens, elapsed_seconds=training_seconds,
               tokens_per_second=cfg.total_tokens / training_seconds,
               student_metrics=evaluate(state.photon, validation), checkpoint_path=path)


if __name__ == "__main__":
    main()
