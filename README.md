# ToneBench

ToneBench is a research benchmark for evaluating how well discrete and quantized
speech representations preserve lexical tone information.

The benchmark focuses on probing discrete units (e.g., K-means, FSQ, RVQ)
extracted from self-supervised speech models and evaluates their ability to
encode tone under controlled downstream tasks.

## Motivation

Discrete speech units are increasingly used in ASR, TTS, and speech-to-speech
systems for efficiency and scalability. However, lexical tone and suprasegmental
information are often poorly evaluated or implicitly degraded during quantization.

ToneBench provides:
- probing tasks for tone and vowel–tone classification
- diagnostics for codebook usage and entropy
- representation-level analysis (e.g., LDA separability)

## Current Scope (v0.1)

- Vowel-aligned segment probing
- Tone classification using LSTM-based probes
- Support for FSQ, RVQ, and K-means representations
- Experiments on Mandarin and Yorùbá

## What ToneBench Is Not (Yet)

- A full prosody benchmark
- An end-to-end ASR/TTS evaluation suite
- A production-ready library

## Example Usage

```bash
python scripts/run_probe.py \
  --config configs/fsq.yaml \
  --task tone
