# Reproducing the Bangla experiments

These are the pilot and training scripts with the machine-specific roots moved to arguments or an environment variable. Use Python with NumPy for Whistle and NumPy, SciPy, SoundFile, PyTorch with CUDA, Transformers, and PEFT for Moonshine. The published runs used CUDA on an RTX 4070 Ti. Whistle additionally used the Cactus inference runtime and a separate Needle/JAX environment.

## Inputs

The scripts expect one data root containing these inputs and create run directories alongside them.

| Relative path | Contents |
|---|---|
| `whistle_bn_pc1_test/fleurs100.tsv` | Frozen 100-clip FLEURS subset, one tab-separated filename and reference per row |
| `whistle_bn_pc1_test/audio/` | The referenced recordings |
| `whistle_bn_release/` | `whistle_bn.cact`, `base_whistle.safetensors`, and `whistle_bn_r64_e6_adapter.safetensors` |
| `whistle_bn_recovery/preprocessing/manifests/medium_train.jsonl` | Authorized training manifest used by the paired readout pilots |
| `whistle_bn_recovery/preprocessing/manifests/general_mix_train.jsonl` | Authorized larger Bangla manifest for LoRA |
| `moonshine_bn_dca_v1/checkpoint/` | [Pinned Moonshine Base BN snapshot](https://huggingface.co/Sanjidh090/moonshine-base-bn/tree/a8d806f5a5e52bd2179f069378bfb32867183870) |

JSONL training rows contain `audio`, `text`, `language`, and `duration` in seconds. Audio paths must resolve on the training machine. The full-corpus scheduler understands local paths and WSL drive mounts. The recordings, manifests and trained adapters are external inputs.

## Run order

1. In the Whistle native and Needle/JAX environments, set `BANGLA_ASR_ROOT` to the data root. Run the native scorer with Cactus and the pilot with Needle/JAX. Replace `$ROOT` with the same data root in the commands.

   ```bash
   python pilot_whistle_dca.py native "$ROOT/whistle_bn_dca_v1/matched"
   python pilot_whistle_dca.py pilot "$ROOT/whistle_bn_dca_v1/matched"
   ```

   Run the timing repeat in a separate output directory. Copy the selection into the parent run directory for the Moonshine readout pilot.

   ```bash
   python pilot_whistle_dca.py pilot "$ROOT/whistle_bn_dca_v1/timing" \
     --readout "$ROOT/whistle_bn_dca_v1/matched/dca-readout.npz" --warm-timing
   cp "$ROOT/whistle_bn_dca_v1/matched/train-selection.json" "$ROOT/whistle_bn_dca_v1/"
   ```

2. In the PyTorch environment, run the Moonshine readout experiment. On Windows, use the Windows path to the same data root.

   ```text
   python pilot_moonshine_dca.py --root D:/bangla-asr
   ```

3. Run the small LoRA pilot, then optionally the short or full continuation. Both continuations use the pilot's step-256 adapter and optimizer state. The full run uses the post-recovery four-clip microbatch implementation in this snapshot.

   ```text
   python train_moonshine_bn_lora.py --root D:/bangla-asr
   python train_moonshine_bn_lora.py --root D:/bangla-asr --run-dir D:/bangla-asr/moonshine_bn_lora_v2 --resume-from D:/bangla-asr/moonshine_bn_lora_v1/step-000256 --steps 1024 --batch 8 --save-every 128
   python train_moonshine_bn_lora.py --root D:/bangla-asr --run-dir D:/bangla-asr/moonshine_bn_lora_full --resume-from D:/bangla-asr/moonshine_bn_lora_v1/step-000256 --full-corpus --batch 8 --save-every 1024
   ```

   Repeat a continuation's command to resume from the latest complete checkpoint in its run directory. The evaluator writes per-clip predictions and scores to that directory. The fork retains only the published aggregates in [results.json](../results.json).
