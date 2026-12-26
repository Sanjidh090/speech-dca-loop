"""Train a Bangla-only Moonshine adapter and score it against its base checkpoint."""

import argparse
import json
import math
from pathlib import Path
import random
import re
import time

from peft import LoraConfig, PeftModel, get_peft_model
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSpeechSeq2Seq, AutoTokenizer

from metrics import edit_distance
from moonshine_full_schedule import FullSchedule, local_audio, record_notebook_results
from pilot_moonshine_dca import audio
from pilot_whistle_dca import normalize, write


BENGALI = re.compile(r"[\u0985-\u09b9\u09dc-\u09e1]")
LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
SEED = 73


def prepare(manifest, heldout, steps, batch, start_step, previous_selection):
    rng = random.Random(SEED + start_step)
    test_refs = {normalize(row["reference"]) for row in heldout}
    already_used = {Path(row["audio"]).as_posix().casefold()
                    for group in previous_selection for row in group}
    required = steps * batch
    capacity = 3 * required
    pool = []
    counts = dict(manifest_rows=0, bangla_eligible=0)
    with manifest.open(encoding="utf-8") as entries:
        for line in entries:
            row = json.loads(line)
            counts["manifest_rows"] += 1
            text, path, duration = row["text"].strip(), row["audio"], row.get("duration")
            if (row.get("language") != "bn" or not BENGALI.search(text) or LATIN.search(text)
                    or duration is None or not 1 <= duration <= 20 or "fleurs" in path.casefold()
                    or normalize(text) in test_refs):
                continue
            if already_used:
                mapped = local_audio(path)
                if mapped is not None and mapped.as_posix().casefold() in already_used:
                    continue
            counts["bangla_eligible"] += 1
            candidate = dict(text=text, audio=path, duration=duration)
            if len(pool) < capacity:
                pool.append(candidate)
            else:
                index = rng.randrange(counts["bangla_eligible"])
                if index < capacity:
                    pool[index] = candidate
    rng.shuffle(pool)
    selected = []
    seen = set()
    for row in pool:
        path = row["audio"]
        local = local_audio(path)
        if local is None or local.as_posix().casefold() in seen:
            continue
        if local.is_file():
            selected.append({**row, "audio": str(local)})
            seen.add(local.as_posix().casefold())
        if len(selected) == required:
            break
    if len(selected) != required:
        raise RuntimeError(f"Found {len(selected)} usable clips for {required} slots.")
    # Limit padding while preserving a shuffled schedule across duration groups.
    selected.sort(key=lambda row: row["duration"])
    batches = [selected[i:i + batch] for i in range(0, len(selected), batch)]
    rng.shuffle(batches)
    return dict(counts=counts, sampled_hours=sum(row["duration"] for row in selected) / 3600,
                steps=steps, batch=batch, start_step=start_step, batches=batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/bangla-asr"))
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=64)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--full-corpus", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    out = args.run_dir or root / "moonshine_bn_lora_v1"
    study = root / "moonshine_bn_dca_v1"
    test_dir = root / "whistle_bn_pc1_test/audio"
    manifest = root / "whistle_bn_recovery/preprocessing/manifests/general_mix_train.jsonl"
    peer = json.loads((study / "results.json").read_text(encoding="utf-8"))
    heldout = peer["scores"]["baseline"]["predictions"]
    generation = peer["generation"]
    if not torch.cuda.is_available():
        raise RuntimeError("The research GPU is required.")
    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=True)
    start_step = 0
    previous_selection = []
    if args.resume_from is not None:
        original = torch.load(args.resume_from / "trainer.pt", map_location="cpu", weights_only=True)
        start_step = original["step"]
        previous_selection = json.loads(
            (args.resume_from.parent / "selection.json").read_text(encoding="utf-8"))["batches"]
    if args.full_corpus:
        schedule = FullSchedule(out, manifest, heldout, start_step, args.batch, BENGALI, LATIN, SEED)
        selection = schedule.info
    else:
        selection_file = out / "selection.json"
        if selection_file.is_file():
            selection = json.loads(selection_file.read_text(encoding="utf-8"))
            if (selection["steps"], selection["batch"], selection.get("start_step", 0)) != (
                    args.steps, args.batch, start_step):
                raise RuntimeError("Resume with the same source step, steps, and batch size.")
        else:
            selection = prepare(manifest, heldout, args.steps, args.batch, start_step, previous_selection)
            write(selection_file, selection)
        schedule = selection["batches"]
    final_step = start_step + selection["steps"]
    print("Training selection", {k: v for k, v in selection.items() if k != "batches"}, flush=True)
    if args.prepare_only:
        return

    model_path = study / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    base = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, local_files_only=True,
                                                      attn_implementation="eager", use_kernels=False).cuda()
    checkpoints = sorted(path for path in out.glob("step-*") if (path / "trainer.pt").is_file())
    checkpoint = checkpoints[-1] if checkpoints else args.resume_from
    if checkpoint is not None:
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=True)
        trainer = torch.load(checkpoint / "trainer.pt", map_location="cpu", weights_only=True)
    else:
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
                                              target_modules=["q_proj", "v_proj"], bias="none"))
        trainer = dict(step=0, seconds=0.0)
    model.print_trainable_parameters()
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
    if checkpoint is not None:
        optimizer.load_state_dict(trainer["optimizer"])
        torch.set_rng_state(trainer["cpu_rng"])
        torch.cuda.set_rng_state(trainer["cuda_rng"])
    eos = generation["eos_token_id"]
    started = time.perf_counter()
    for step in range(trainer["step"] + 1, final_step + 1):
        rows = schedule[step - start_step - 1]
        if args.full_corpus:
            done = (step - start_step - 1) / selection["steps"]
            optimizer.param_groups[0]["lr"] = 5e-5 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * done)))
            waves, valid = [], []
            for row in rows:
                try:
                    wav, duration = audio(Path(row["audio"]), device="cpu")
                    if not 0.25 <= duration <= 30:
                        raise ValueError(f"Decoded duration {duration:.3f} seconds is outside the training window.")
                except (OSError, RuntimeError, ValueError) as error:
                    with (out / "audio-skips.jsonl").open("a", encoding="utf-8") as skipped:
                        skipped.write(json.dumps(dict(step=step, audio=row["audio"], reason=str(error))) + "\n")
                    continue
                waves.append(wav[0])
                valid.append(row)
            if not valid:
                raise RuntimeError(f"No decodable audio at optimizer step {step}.")
            rows = valid
        else:
            waves = [audio(Path(row["audio"]), device="cpu")[0][0] for row in rows]
        waves_tensor = pad_sequence(waves, batch_first=True).cuda()
        lengths = torch.tensor([len(wave) for wave in waves], device="cuda")
        mask = (torch.arange(waves_tensor.shape[1], device="cuda")[None, :] < lengths[:, None]).long()
        texts = tokenizer([row["text"] for row in rows], add_special_tokens=False,
                          truncation=True, max_length=159).input_ids
        labels = pad_sequence([torch.tensor(ids + [eos]) for ids in texts], batch_first=True,
                              padding_value=-100).cuda()
        optimizer.zero_grad(set_to_none=True)
        microbatch = 4 if args.full_corpus else len(rows)
        tokens_in_batch = (labels != -100).sum()
        loss = torch.zeros((), device="cuda")
        for offset in range(0, len(rows), microbatch):
            part = slice(offset, offset + microbatch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                part_loss = model(input_values=waves_tensor[part], attention_mask=mask[part],
                                  labels=labels[part], use_cache=False).loss
            if not torch.isfinite(part_loss):
                raise RuntimeError(f"Nonfinite loss at step {step}.")
            weighted_loss = part_loss * (labels[part] != -100).sum() / tokens_in_batch
            weighted_loss.backward()
            loss += weighted_loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        seconds = trainer["seconds"] + time.perf_counter() - started
        log_every = 32 if args.full_corpus else 8
        if step == start_step + 1 or (step - start_step) % log_every == 0:
            progress = dict(step=step, final_step=final_step, loss=float(loss.detach()), seconds=seconds)
            write(out / "progress.json", progress)
            print(progress, flush=True)
        if (step - start_step) % args.save_every == 0 or step == final_step:
            dest = out / f"step-{step:06d}"
            staging = out / f"staging-{step:06d}-{time.time_ns()}"
            model.save_pretrained(staging)
            torch.save(dict(step=step, seconds=seconds, optimizer=optimizer.state_dict(),
                            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                       staging / "trainer.pt")
            staging.rename(dest)
            print("Saved", dest, flush=True)

    if (out / "results.json").exists():
        print("Final comparison is already saved.", flush=True)
        return
    model.eval()

    @torch.inference_mode()
    def evaluate(name):
        def decode(wave):
            encoded = base.get_encoder()(input_values=wave)
            ids = base.generate(encoder_outputs=encoded, **generation)[0]
            return tokenizer.decode(ids.tolist(), skip_special_tokens=True)

        for row in heldout[:2]:
            wave, _ = audio(test_dir / row["clip"])
            decode(wave)
        predictions = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        duration = 0
        for row in heldout:
            wave, seconds = audio(test_dir / row["clip"])
            predictions.append(dict(clip=row["clip"], reference=row["reference"], hypothesis=decode(wave)))
            duration += seconds
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        refs = [normalize(row["reference"]) for row in predictions]
        hyps = [normalize(row["hypothesis"]) for row in predictions]
        score = dict(wer=100 * sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
                     / sum(len(r.split()) for r in refs),
                     cer=100 * sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / sum(map(len, refs)),
                     blanks=hyps.count(""), seconds=elapsed, rtf=elapsed / duration, clips=len(refs))
        write(out / f"{name}.json", dict(scores=score, predictions=predictions))
        print(name, score, flush=True)
        return score

    if args.resume_from is None:
        with model.disable_adapter():
            original = evaluate("baseline")
        earlier = None
    else:
        original = json.loads((args.resume_from.parent / "results.json").read_text(encoding="utf-8"))["baseline"]
        model.load_adapter(args.resume_from, adapter_name="starting_checkpoint")
        model.set_adapter("starting_checkpoint")
        earlier = evaluate("starting-checkpoint")
        model.set_adapter("default")
    adapted = evaluate("lora")
    result = dict(baseline=original, starting_checkpoint=earlier, lora=adapted,
                  start_step=start_step, step=final_step, sampled_hours=selection["sampled_hours"])
    write(out / "results.json", result)
    if args.full_corpus:
        record_notebook_results(out, result)


if __name__ == "__main__":
    main()
