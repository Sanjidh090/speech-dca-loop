"""Matched Bangla Moonshine baseline/readout accuracy and warmed timing."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoTokenizer

from metrics import edit_distance
from moonshine_full_schedule import local_audio
from pilot_whistle_dca import normalize, write


def audio(path, device="cuda"):
    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    seconds = len(samples) / rate
    samples = samples.mean(1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    samples = np.pad(samples, (0, -len(samples) % 320))
    return torch.from_numpy(samples[None]).to(device), seconds


class CrossLayerReadout(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = torch.nn.Linear(width, 2)
        torch.nn.init.zeros_(self.gate.weight)
        torch.nn.init.zeros_(self.gate.bias)

    def forward(self, final, early):
        def unit(value):
            return value * (value.square().mean(-1, keepdim=True) + 1e-5).rsqrt()

        previous = torch.cat((early[:, :1], early[:, :-1]), dim=1)
        gate = 0.25 * self.gate(unit(final)).tanh()
        return final + gate[..., :1] * unit(early) + gate[..., 1:] * unit(early - previous)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/bangla-asr"))
    parser.add_argument("--timing-runs", type=int, default=2)
    args = parser.parse_args()

    root = args.root
    out = root / "moonshine_bn_dca_v1"
    whistle = root / "whistle_bn_dca_v1"
    test = root / "whistle_bn_pc1_test"
    checkpoint = out / "checkpoint"
    excluded = set(json.loads((whistle / "matched/excluded-over-30s.json").read_text()))
    with (test / "fleurs100.tsv").open(encoding="utf-8", newline="") as source:
        heldout = [(test / "audio" / name, ref) for name, ref in csv.reader(source, delimiter="\t")
                   if name not in excluded]
    assert len(heldout) == 98
    whisper_rows = json.loads((whistle / "matched/original-cact.json").read_text(encoding="utf-8"))
    assert [(row["clip"], row["reference"]) for row in whisper_rows["predictions"]] == [
        (path.name, ref) for path, ref in heldout]

    if not torch.cuda.is_available():
        raise RuntimeError("Moonshine comparison requires the research GPU.")
    torch.manual_seed(73)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint, local_files_only=True,
                                                      attn_implementation="eager").cuda().eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    encoder = model.get_encoder()
    readout = CrossLayerReadout(model.config.hidden_size).cuda()
    config = model.generation_config
    start = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else config.decoder_start_token_id
    eos = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else config.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else config.pad_token_id
    generation = dict(decoder_start_token_id=start, eos_token_id=eos, pad_token_id=pad,
                      num_beams=5, no_repeat_ngram_size=3, repetition_penalty=1.2,
                      max_new_tokens=160)
    print("Loaded checkpoint on", torch.cuda.get_device_name(), flush=True)

    def encode(wave, capture):
        if not capture:
            return encoder(input_values=wave), None
        tapped = []

        def tap(_module, args, kwargs):
            tapped.append(kwargs["hidden_states"] if "hidden_states" in kwargs else args[0])

        handle = encoder.layers[0].register_forward_pre_hook(tap, with_kwargs=True)
        try:
            encoded = encoder(input_values=wave)
        finally:
            handle.remove()
        if len(tapped) != 1 or tapped[0].shape != encoded.last_hidden_state.shape:
            raise RuntimeError("Early encoder states did not match the Moonshine output grid.")
        return encoded, tapped[0]

    train = root / "whistle_bn_recovery/preprocessing/manifests/medium_train.jsonl"
    references = {row["audio"]: row["text"] for row in
                  map(json.loads, train.read_text(encoding="utf-8").splitlines())}
    selected = json.loads((whistle / "train-selection.json").read_text(encoding="utf-8"))
    if len(selected) != 128:
        raise RuntimeError("Expected the 128 recorded clips from the Whistle pilot.")
    optimizer = torch.optim.Adam(readout.parameters(), lr=0.002)
    train_start = time.perf_counter()
    for offset in range(0, len(selected), 2):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for source in selected[offset:offset + 2]:
            path = local_audio(source)
            if path is None:
                raise ValueError(f"Unsupported path in training selection: {source}")
            wave, _ = audio(path)
            labels = tokenizer(references[source], add_special_tokens=False).input_ids + [eos]
            target = torch.tensor([labels], device="cuda")
            with torch.no_grad():
                encoded, early = encode(wave, capture=True)
            out_enc = replace(encoded, last_hidden_state=readout(encoded.last_hidden_state, early))
            loss = model(encoder_outputs=out_enc, labels=target, use_cache=False).loss
            (loss / 2).backward()
            losses.append(float(loss.detach()))
        if not all(np.isfinite(losses)):
            raise RuntimeError("Nonfinite readout training loss.")
        optimizer.step()
        step = offset // 2 + 1
        if step == 1 or step % 16 == 0:
            print("update", step, "loss", statistics.mean(losses), flush=True)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_start
    torch.save(readout.state_dict(), out / "dca-readout.pt")
    readout.eval()

    @torch.inference_mode()
    def transcribe(wave, use_readout):
        encoded, early = encode(wave, use_readout)
        if use_readout:
            encoded = replace(encoded, last_hidden_state=readout(encoded.last_hidden_state, early))
        ids = model.generate(encoder_outputs=encoded, **generation)[0]
        return tokenizer.decode(ids.tolist(), skip_special_tokens=True), len(ids) - 1

    def evaluate(use_readout):
        torch.cuda.synchronize()
        started = time.perf_counter()
        predictions, audio_seconds = [], 0
        for path, ref in heldout:
            wave, seconds = audio(path)
            hyp, tokens = transcribe(wave, use_readout)
            predictions.append(dict(clip=path.name, reference=ref, hypothesis=hyp, output_tokens=tokens))
            audio_seconds += seconds
        torch.cuda.synchronize()
        wall = time.perf_counter() - started
        refs = [normalize(row["reference"]) for row in predictions]
        hyps = [normalize(row["hypothesis"]) for row in predictions]
        wer = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)) / sum(
            len(r.split()) for r in refs)
        cer = sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / sum(map(len, refs))
        return dict(predictions=predictions, wer=100 * wer, cer=100 * cer, blanks=hyps.count(""),
                    capped=sum(row["output_tokens"] >= generation["max_new_tokens"] for row in predictions),
                    audio_seconds=audio_seconds, seconds=wall, rtf=wall / audio_seconds)

    for path, _ in heldout[:2]:
        wave, _ = audio(path)
        for use_readout in (False, True):
            transcribe(wave, use_readout)
    scores = {"baseline": [], "dca": []}
    for repeat in range(args.timing_runs):
        for variant in (("baseline", "dca") if repeat % 2 == 0 else ("dca", "baseline")):
            result = evaluate(variant == "dca")
            if scores[variant] and scores[variant][0]["predictions"] != result["predictions"]:
                raise RuntimeError(f"{variant} decoding changed across repeated passes.")
            scores[variant].append(result)
            print(variant, repeat + 1, {k: v for k, v in result.items() if k != "predictions"}, flush=True)
    summary = {}
    for variant, passes in scores.items():
        summary[variant] = {**passes[0], "seconds": statistics.median(p["seconds"] for p in passes),
                            "rtf": statistics.median(p["rtf"] for p in passes),
                            "timing_seconds": [p["seconds"] for p in passes]}
    write(out / "results.json", dict(train_seconds=train_seconds, training_updates=64,
                                    training_clips=128, gpu=torch.cuda.get_device_name(),
                                    generation=generation, scores=summary))


if __name__ == "__main__":
    main()
