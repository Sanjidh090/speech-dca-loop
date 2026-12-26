"""Compare released Whistle and a trainable cross-layer readout on fixed FLEURS clips."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata

import numpy as np


ROOT = Path(os.environ.get("BANGLA_ASR_ROOT", "/mnt/d/bangla-asr"))
RELEASE = ROOT / "whistle_bn_release"
TEST = ROOT / "whistle_bn_pc1_test"
TRAIN = ROOT / "whistle_bn_recovery/preprocessing/manifests/medium_train.jsonl"


def normalize(text):
    return " ".join("".join(c for c in unicodedata.normalize("NFC", text)
                            if not unicodedata.category(c).startswith("P")).split())


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def pad_wave(wave, size):
    return np.pad(wave, (0, size - len(wave))).astype(np.float32)


def report(out, name, clips, hypotheses, seconds):
    import jiwer

    refs = [normalize(text) for _, text in clips]
    hyps = [normalize(hyp) for hyp in hypotheses]
    words = jiwer.process_words(refs, hyps)
    scores = dict(clips=len(clips), wer=100 * words.wer, cer=100 * jiwer.cer(refs, hyps),
                  deletions=words.deletions, correct=words.hits, insertions=words.insertions,
                  substitutions=words.substitutions, blanks=hyps.count(""),
                  elapsed_seconds=seconds)
    write(out / f"{name}.json", dict(scores=scores, predictions=[
        dict(clip=path.name, reference=ref, hypothesis=hyp)
        for (path, ref), hyp in zip(clips, hypotheses, strict=True)]))
    print(name, scores, flush=True)


def native(clips, out):
    import cactus

    model = cactus.Whistle(weights=str(RELEASE / "whistle_bn.cact"))
    start = time.perf_counter()
    hypotheses = [model.transcribe(str(path), language="bn")["text"] for path, _ in clips]
    report(out, "original-cact", clips, hypotheses, time.perf_counter() - start)


def pilot(clips, out, updates, train_limit, readout_path, warm_timing):
    import jax
    import jax.numpy as jnp
    import optax
    from needle.model import whistle_finetune as wf
    from needle.model.quantize import WEIGHT_BITS, configure_deploy, cq_ste_params
    from needle.model.whistle import Stem, Whistle, _aq

    print("JAX devices", jax.devices(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("The matched training pilot requires the research GPU.")
    params, base_cfg = wf.load_base(str(RELEASE / "base_whistle.safetensors"))
    params = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), params)
    adapter = wf.read_adapter(str(RELEASE / "whistle_bn_r64_e6_adapter.safetensors"))
    tok = wf.WhistleTokenizer(adapter.get("pieces") or (), adapter.get("languages") or base_cfg.languages)
    model = Whistle(replace(base_cfg, text=tok.text, languages=tok.languages))
    cfg = model.cfg
    configure_deploy(act_bits=8, kv_bits=8)
    lora = {tuple(key.split("/")): jax.tree.map(jnp.asarray, value)
            for key, value in adapter["lora"].items()}
    params = cq_ste_params(wf.tuned_params(params, base_cfg, tok, lora,
        adapter["scale"], adapter.get("rows")), WEIGHT_BITS)
    bn = cfg.tag("bn")
    token_limit = 96
    batch = 4

    @jax.jit
    def encode(weights, wave, lengths):
        (final, frames), inter = model.apply(
            {"params": weights}, wave, lengths, True, method=Whistle.encode,
            capture_intermediates=lambda module, method: isinstance(module, Stem) and method == "__call__",
            mutable=["intermediates"])
        early = inter["intermediates"]["stem"]["__call__"][0][0]
        early = jnp.pad(early, ((0, 0), (0, final.shape[1] - early.shape[1]), (0, 0)))
        return final, early, frames

    def cross_layer_readout(gate, final, early, frames):
        early = jnp.where(jnp.arange(early.shape[1])[None, :, None] < frames[:, None, None], early, 0)
        previous = jnp.concatenate((early[:, :1], early[:, :-1]), axis=1)
        def unit(x):
            return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-5)
        sources = (unit(early), unit(early - previous))
        dynamic = 0.25 * jnp.tanh(unit(final) @ gate["weights"] + gate["bias"])
        return final + sum(dynamic[..., i:i + 1] * source for i, source in enumerate(sources))

    @jax.jit
    def logits(weights, tokens, enc, frames):
        return model.apply({"params": weights}, tokens, enc, frames, True, method=Whistle.logits)

    def last_logits(module, tokens, enc, frames, position):
        decoded = module.decode(tokens, enc, frames, True)
        frame = _aq(decoded, True)[:, position].astype(jnp.float32)
        return frame @ module.embedding.embedding.T.astype(jnp.float32)

    @jax.jit
    def next_token(weights, tokens, enc, frames, position):
        return model.apply({"params": weights}, tokens, enc, frames, position, method=last_logits)

    if readout_path is not None:
        with np.load(readout_path) as stored:
            gate = {key: jnp.asarray(stored[key]) for key in ("weights", "bias")}
    else:
        rng = np.random.default_rng(73)
        train_rows = [json.loads(line) for line in TRAIN.read_text(encoding="utf-8").splitlines()]
        audio_cap = 12 * wf.SAMPLE_RATE
        frozen_audio = {hashlib.sha256(path.read_bytes()).digest() for path, _ in clips}
        frozen_text = {normalize(text) for _, text in clips}
        examples = []
        used = []
        for idx in rng.permutation(len(train_rows)):
            row = train_rows[idx]
            path = TRAIN.parent / row["audio"]
            text = row["text"]
            ids = [cfg.bos, bn, *tok.encode(text), cfg.eos]
            if (not path.is_file() or len(ids) > token_limit or normalize(text) in frozen_text
                    or hashlib.sha256(path.read_bytes()).digest() in frozen_audio):
                continue
            wave = wf.read_audio(str(path))
            if 0 < len(wave) <= audio_cap:
                examples.append((wave, ids))
                used.append(str(path))
            if len(examples) == train_limit:
                break
        if len(examples) != train_limit:
            raise RuntimeError(f"Found only {len(examples)} eligible training clips")
        write(out / "train-selection.json", used)

        cached = []
        for at in range(0, len(examples), batch):
            part = examples[at:at + batch]
            waves = np.stack([pad_wave(wave, audio_cap) for wave, _ in part])
            lengths = np.asarray([len(wave) for wave, _ in part], np.int32)
            labels = np.stack([np.pad(ids, (0, token_limit - len(ids)), constant_values=cfg.pad)
                               for _, ids in part]).astype(np.int32)
            cached.append((*encode(params, waves, lengths), labels))
        print("Encoded training clips", len(examples), flush=True)

        gate = dict(weights=jnp.zeros((cfg.dim, 2)), bias=jnp.zeros(2))
        optimizer = optax.adam(0.002)
        state = optimizer.init(gate)

        def loss(gate, weights, final, early, frames, labels):
            enc = cross_layer_readout(gate, final, early, frames)
            output = logits(weights, labels[:, :-1], enc, frames)
            target = labels[:, 1:]
            valid = (target != cfg.pad) & (target != bn)
            return (optax.softmax_cross_entropy_with_integer_labels(output, target) * valid).sum() / valid.sum()

        @jax.jit
        def step(gate, state, weights, batch_data):
            value, grad = jax.value_and_grad(loss)(gate, weights, *batch_data)
            delta, state = optimizer.update(grad, state)
            return optax.apply_updates(gate, delta), state, value

        history = []
        for i in range(updates):
            gate, state, value = step(gate, state, params, cached[i % len(cached)])
            history.append(float(value))
            if not np.isfinite(history[-1]):
                raise RuntimeError("The modified readout produced nonfinite loss.")
            if i == 0 or (i + 1) % 16 == 0:
                print("update", i + 1, "loss", history[-1], flush=True)
        np.savez(out / "dca-readout.npz", **{key: np.asarray(value) for key, value in gate.items()})
        write(out / "train-loss.json", history)

    def evaluate(name, use_dca):
        predictions = []
        start = time.perf_counter()
        for at in range(0, len(clips), batch):
            part = clips[at:at + batch]
            waves = [wf.read_audio(str(path)) for path, _ in part]
            if any(len(wave) > 30 * wf.SAMPLE_RATE for wave in waves):
                raise RuntimeError("A test clip exceeds Whistle's 30-second window.")
            clip_seconds = 15 if max(map(len, waves)) <= 15 * wf.SAMPLE_RATE else 30
            final, early, frames = encode(params, np.stack([pad_wave(wave, clip_seconds * wf.SAMPLE_RATE)
                                                             for wave in waves]),
                                          np.asarray(list(map(len, waves)), np.int32))
            enc = cross_layer_readout(gate, final, early, frames) if use_dca else final
            tokens = np.full((len(part), token_limit), cfg.pad, np.int32)
            tokens[:, 0], tokens[:, 1] = cfg.bos, bn
            done = np.zeros(len(part), bool)
            for pos in range(1, token_limit - 1):
                scores = np.array(next_token(params, tokens, enc, frames, pos)[:, :tok.text])
                scores[:, [cfg.pad, cfg.bos]] = -np.inf
                picked = scores.argmax(axis=-1)
                tokens[:, pos + 1] = np.where(done, cfg.pad, picked)
                done |= picked == cfg.eos
                if done.all():
                    break
            predictions.extend(tok.sp.decode([int(x) for x in row[2:] if x not in (cfg.pad, cfg.eos)])
                               for row in tokens)
            if (at // batch) % 5 == 0:
                print(name, len(predictions), flush=True)
        report(out, name, clips, predictions, time.perf_counter() - start)

    evaluate("original-jax", False)
    evaluate("dca-jax", True)
    if warm_timing:
        evaluate("dca-jax-warm", True)
        evaluate("original-jax-warm", False)
        evaluate("original-jax-warm-repeat", False)
        evaluate("dca-jax-warm-repeat", True)


def main():
    import soundfile

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("native", "pilot"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--readout", type=Path)
    parser.add_argument("--warm-timing", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (TEST / "fleurs100.tsv").open(encoding="utf-8", newline="") as source:
        clips = [(TEST / "audio" / name, ref) for name, ref in csv.reader(source, delimiter="\t")]
    clips = clips[:args.test_count]
    if len(clips) != args.test_count or not all(path.is_file() for path, _ in clips):
        raise RuntimeError("The fixed FLEURS benchmark is incomplete.")
    eligible, excluded = [], []
    for path, text in clips:
        audio = soundfile.info(path)
        if audio.frames <= 30 * audio.samplerate:
            eligible.append((path, text))
        else:
            excluded.append(path.name)
    clips = eligible
    write(args.out / "excluded-over-30s.json", excluded)
    print("Matched test clips", len(clips), "excluded over 30 seconds", len(excluded), flush=True)
    if args.mode == "native":
        native(clips, args.out)
    else:
        pilot(clips, args.out, args.updates, args.train_count, args.readout, args.warm_timing)


if __name__ == "__main__":
    main()
