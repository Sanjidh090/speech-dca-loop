# Bangla ASR experiment notes

I used the [DCA and Encoder Looping paper](https://arxiv.org/abs/2612.39586) and its [reference implementation](https://github.com/aksy1999/speech-dca-loop) to ask a smaller question. Can an inexpensive connection to early encoder features improve either of the Bangla recognizers I already have? After that test I ran LoRA by itself on Moonshine, so I could see how much ordinary adaptation would do. [Saved measurements](results.json) · [Experiment scripts](code)

## Benchmark

Every row here uses the same 98 Bangla FLEURS clips and references, in the same order. I started from a frozen 100-clip subset and excluded two clips longer than 30 seconds for the Whistle JAX comparison. The matched set contains 1,396.38 seconds of audio. WER and CER use NFC text normalization with punctuation removed and whitespace collapsed. RTF is elapsed transcription time divided by audio duration. Lower values are better for all three metrics.

I used an RTX 4070 Ti for the JAX and PyTorch variants. The released Whistle package ran through Cactus with its own decoder. RTF is best compared within a runtime and timing protocol.

## 1. Whistle Bangla

I measured my deployed `r64_e6` export (`whistle_bn.cact`) in Cactus and rebuilt the same base-plus-adapter checkpoint in JAX. I froze the JAX encoder and decoder, then trained a small residual readout at the encoder output for 64 updates on 128 clips. It mixes the early stem state and its first temporal difference into the final state through two input-dependent gates initialized to zero. This experiment used one encoder pass.

| Run | WER | CER | Deleted words | Correct words |
|---|---:|---:|---:|---:|
| Released Cactus package | 24.22% | 10.22% | 102 | 1,596 |
| JAX baseline, initial process | 33.28% | 23.37% | 116 | 1,564 |
| JAX readout, initial process | 26.78% | 14.35% | 56 | 1,615 |
| JAX baseline, fresh process | 32.89% | 22.06% | 112 | 1,568 |
| Same JAX readout, fresh process | 37.03% | 24.24% | 107 | 1,554 |

The initial readout run cut deletions by 60, but the overall WER gain reversed in a fresh process. Repeated passes in that process reproduced its transcripts. I have not isolated the cause of the process-to-process variation. The readout stayed in JAX, so Cactus served as the deployment reference.

The Cactus package took 52.44 seconds (RTF **0.03756**). The original and modified JAX paths had median warmed RTFs of **0.00614** and **0.00621**, respectively. The original JAX path took 8.57 seconds and the modified path took 8.67 seconds. Initial JAX timings included compilation and are retained in the aggregate file.

## 2. Moonshine Base BN with the same readout

I used the published [Moonshine Base BN checkpoint](https://huggingface.co/Sanjidh090/moonshine-base-bn/tree/a8d806f5a5e52bd2179f069378bfb32867183870). The first encoder block's input supplied the early features. I froze the model and trained only the two readout gates for 64 updates on the same 128 training clips as the Whistle pilot. Training took 11.06 seconds. Both variants used five-beam decoding, a three-token no-repeat constraint, a repetition penalty of 1.2, and a cap of 160 new tokens. Neither hit the cap or returned a blank. RTF is the median of two warmed passes, run in opposite orders.

| Run | WER | CER | Median elapsed | RTF |
|---|---:|---:|---:|---:|
| Original Moonshine | 31.12% | 11.65% | 71.55 s | 0.05124 |
| Moonshine with the readout | 35.35% | 13.97% | 72.47 s | 0.05190 |

The readout added 4.23 WER points and 2.32 CER points. That tells me this particular connection and training recipe hurt accuracy on this set. The paper's full DCA and looping recipe remains a separate experiment.

## 3. Bangla-only LoRA on Moonshine

I trained rank-16, alpha-32 LoRA on the query and value projections using AdamW, batch size eight, and a learning rate of 0.00005 in the first pilot. The manifest filters required a Bangla language tag and Bengali letters, excluded transcripts with Latin letters, and excluded FLEURS paths and exact normalized references matching the held-out set. The filters operate on metadata and transcripts.

| Run | Additional training | WER | CER | RTF |
|---|---|---:|---:|---:|
| Original Moonshine | Published checkpoint | 31.12% | 11.65% | 0.05059 |
| LoRA step 256 | 2,048 clips, 3.29 h | 29.25% | **9.46%** | 0.06156 |
| Short continuation, step 1,280 | 8,192 new clips, 13.08 h from step 256 | 29.74% | 10.05% | 0.06177 |
| Full continuation, step 160,273 | 1,280,133 scheduled paths, 2,423.74 h from step 256 | **27.28%** | 9.48% | 0.06043 |

The full run started again from step 256 with its saved adapter, optimizer, and RNG state. The corpus had 1,325,152 manifest rows. The schedule excluded 839 rows by language or script and 44,180 repeated source paths. Of the scheduled clips, one decode-skip record was logged during training. I used a cosine learning-rate schedule from 0.00005 toward 0.000005 over 160,017 additional updates. After a stall, I resumed from step 4,352 and split each eight-clip optimizer batch into groups of four for forward and backward passes, weighting gradients by supervised token count.

For the full run, step 256 and step 160,273 were timed in the same evaluation session with two warm-up clips apiece. The original model and short-continuation RTFs came from their earlier sessions. The full checkpoint improved WER by 1.97 points over step 256, while CER rose by 0.02 points. These are single-run results on one test subset. The step-256 pilot's 95% paired clip-bootstrap interval was 0.19–3.49 points of WER improvement over the original checkpoint. That interval measures test-clip variation.

## What is saved here

[The aggregate record](results.json) retains both Whistle processes, the warmed timing measurements, the Moonshine readout test, and all three LoRA stages. It contains no audio, transcripts, checkpoints, or private dataset manifests. [The experiment code](code) documents the inputs needed to rerun the pilots with an authorized corpus.
