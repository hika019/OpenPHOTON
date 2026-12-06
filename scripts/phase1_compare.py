"""Run equal-token Phase 1 comparisons on the pinned Phase 0 WikiText shards."""
import argparse
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from configs.s1 import S1Config
from configs.s2 import S2Config
from configs.s3 import S3Config
from data.stream_dataset import ShardStreamLoader
from photon.pretrained import MODEL_ID, MODEL_REVISION
from scripts.phase0_wikitext import DATASET_REVISION, UPSTREAM_SHA, evaluate
from train import s2_step, s3_step, train_s1

STAGES = {"s1": (S1Config, train_s1), "s2": (S2Config, s2_step), "s3": (S3Config, s3_step)}
RECIPES = {
    "A": ("s1", "s2", "s3"),
    "B": ("s1", "s2", "s3"),
    "C": ("s3",),
    "D": ("s3",),
    "E": ("s3",),
}


def validation_batches(path):
    loader = ShardStreamLoader(str(path), batch_size=1)
    return [loader.next_batch() for _ in range(loader.index["total_rows"])]


def run(args, record):
    stages = RECIPES[args.recipe]
    if args.steps < len(stages):
        raise ValueError("Budget must allow at least one step per stage.")
    steps, remainder = divmod(args.steps, len(stages))
    validation = validation_batches(args.shards / "validation")
    torch.manual_seed(args.seed)
    checkpoint = None
    position = None
    consumed = 0
    tokens_per_step = args.micro_batch * 2048
    train_root = args.shards / "train"
    data = ShardStreamLoader(str(train_root), batch_size=args.micro_batch)
    if data.index["total_tokens"] < args.steps * tokens_per_step:
        raise ValueError("Train shards must contain the full shared token budget.")

    record(experiment_id=f"phase1-{args.recipe}", status="started",
           repository_commit_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           upstream_commit_sha=UPSTREAM_SHA, teacher_model=MODEL_ID,
           teacher_model_revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
           dataset_revision=DATASET_REVISION, dataset_order="Phase 0 train shards, sequential",
           seed=args.seed, planned_tokens=args.steps * tokens_per_step)
    for index, stage in enumerate(stages):
        config, trainer = STAGES[stage]
        stage_steps = steps + (index < remainder)
        cfg = config(micro_batch_size=args.micro_batch, shard_dir=str(train_root),
                     total_tokens=stage_steps * tokens_per_step)
        if stage != "s1":
            cfg.init_from = str(checkpoint) if checkpoint is not None else None
        if args.recipe == "C":
            cfg.rec_weight = 0.0
        if args.recipe == "B" and stage != "s1":
            cfg.rec_in_chunk_space = True
        if args.recipe in ("D", "E"):
            cfg.ce_weight = 0.1
            cfg.rec_weight = 0.0
            cfg.paper_rec_weight = 0.1
            cfg.hidden_weight = 0.1
            cfg.random_init = args.recipe == "E"
        state, optimizer = trainer.build_state(cfg)
        if position is not None:
            state.loader = ShardStreamLoader(cfg.shard_dir, cfg.micro_batch_size, *position)

        record(stage=stage, status="stage-started", config=asdict(cfg), optimizer=optimizer,
               scheduler=None, effective_batch=cfg.micro_batch_size,
               trainable_parameters=sum(p.numel() for p in state.photon.parameters() if p.requires_grad))
        state.photon.eval()
        if index == 0:
            record(stage=stage, consumed_tokens=0, teacher_metrics=evaluate(state.teacher.logits, validation),
                   student_metrics=evaluate(state.photon, validation))
        state.photon.train()
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, stage_steps + 1):
            begin = time.perf_counter()
            loss = trainer.train_step(state)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            consumed += tokens_per_step
            record(stage=stage, step=step, consumed_tokens=consumed, elapsed_seconds=elapsed,
                   tokens_per_second=tokens_per_step / elapsed, train_loss_components=loss,
                   peak_vram_allocated=torch.cuda.max_memory_allocated(),
                   peak_vram_reserved=torch.cuda.max_memory_reserved())
        position = state.loader.shard_idx, state.loader.offset
        checkpoint = args.output / f"{stage}.pt"
        trainer.checkpoint(state, checkpoint)
        state.photon.eval()
        record(stage=stage, status="stage-complete", consumed_tokens=consumed,
               checkpoint_path=str(checkpoint), student_metrics=evaluate(state.photon, validation))
        del state
        torch.cuda.empty_cache()
    record(status="complete", optimizer_steps=args.steps, consumed_tokens=consumed, unique_tokens=consumed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("shards", type=Path, help="Phase 0 directory containing train/ and validation/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.micro_batch < 1:
        parser.error("--micro-batch must be positive")
    args.output.mkdir(parents=True)
    with (args.output / "metrics.jsonl").open("w", buffering=1) as log:
        def record(**row):
            line = json.dumps(row, allow_nan=False)
            print(line, file=log)
            print(line, flush=True)

        try:
            run(args, record)
        except Exception as error:
            record(status="failed", error_type=type(error).__name__, failure_reason=str(error))
            raise


if __name__ == "__main__":
    main()
