# FITQ models

FITQ is a weight format for large language models. llama.cpp reads FITQ 2.0 folders: the
`*.safetensors` shards together with `fitq_manifest.json`, `config.json` and the tokenizer files.

## How to load

Pass the folder as the model:

    llama-cli -m /path/to/model-folder -p "Hello"

The folder is recognized by its `fitq_manifest.json`. The weights stay in their FITQ form in memory
and are decoded while the product is computed, on the card (Ampere or newer) or on the CPU. The CPU
path is a reference decoder and is slow.

At load the manifest signature and digest and the digests of the tensor records are checked, and
every tensor is checked against the layout this build writes itself. A damaged or incomplete
download stops with a message.

## What has an importer

The layers above are only the storage format. A model also needs an importer that knows its tensor
names. There are importers for Muse Glimmer 1.5, Qwen4 (MoE) and the Qwen 3 / 3.5 dense family
with its DFlash drafters. Support for a particular model is proven only by running it.

## Limits

- Split across cards: `-sm layer` only. `-sm tensor` and `-sm row` are refused.
- Expert cache and expert streaming: not used for FITQ experts. Experts kept in host memory run on
  the CPU, which is slow. Where possible keep whole layers on the card.
- The expert arena and op offload are not used with FITQ.
- Vision parts of a folder are not loaded.
- Muse Glimmer from a FITQ folder stores attention keys in another order than its GGUF files. Files
  made for the GGUF form do not fit it and are refused: sparse-attention maps, LoRA adapters and
  saved states.

## Refused

- FITQ tensor types in a GGUF file, and GGUF files that carry FITQ data in other layouts.
- FITQ 1.0 single files.
- FITQ 2.0 folders that are partial or trimmed, or that require a feature this build lacks.
- Output rotations of size 2, 4 or 8 (1 and 16 or more are read).
- Architectures whose import would need attention rows reordered inside a rotation block.
- A row table that is also the output matrix (tied embeddings).
- A single tensor record of 4 GiB or more.
