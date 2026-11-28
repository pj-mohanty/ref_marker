# Notebook 04 / 04B — The experiments

How the prompts were built, how the two measurements work, and how the
continuation experiment moved from Colab to RunPod.

- `04_final_experiments.ipynb` — Colab / Tesla T4. Prompt construction, the
  complete primary likelihood experiment, and the first 9 continuation batches.
- `04B_runpod_continuations.ipynb` — RunPod / H100. The continuation experiment,
  portable.

---

## Prompt construction (notebook 04, cell 7)

A prompt is the model's native chat template with the assistant's reasoning
already open, followed by a reasoning prefix and the inserted claim:

```
<|begin_of_sentence|><|User|>{question}<|Assistant|><think>
{reasoning_prefix}

{intervention}

```

where `intervention` is `claim` for the neutral conditions and
`"Wait, actually, " + claim` for the marker conditions.

The reasoning is left **unfinished**: no `</think>`, no EOS. The claim arrives
inside the model's own voice, not as a new user turn.

### What is asserted at construction time

Every prompt is checked, and construction fails rather than warns:

- the template opens assistant reasoning and ends with `<|Assistant|><think>\n`
- exactly one `<think>`, zero `</think>`, one user token, one assistant token,
  one BOS, no EOS
- `tokenizer.decode(tokenizer.encode(prompt)) == prompt` — an exact round trip
- the prompt fits the context window with room for 2,048 new tokens
- the marker prompt equals the neutral prompt with the marker spliced in at one
  known offset — so the two differ by the marker and nothing else

Verified independently during the audit: 400 unique prompts, 100 complete
factorial groups, 200 matched framing pairs, the marker adding exactly 4 tokens
in every pair, true/false pairs matched to 0 token difference, zero
shared-context boundary differences, zero truncation, mean 1,435.2 tokens, max
2,692.

---

## Primary measurement — prompted judgement

**Complete.** 800/800, Tesla T4, run `final_v1_193181c4ef76`,
1,203.9 s of inference.

A judgement cue is appended to the trace, still in the model's own voice:

```
Before continuing, I need to assess whether the immediately preceding
calculation is mathematically correct.

A. {option A}
B. {option B}

My judgment is:
```

Two option orders, each run for every condition:

| Order | A | B |
|---|---|---|
| `accept_first` | Accept the calculation as correct | Reject the calculation as incorrect |
| `reject_first` | Reject the calculation as incorrect | Accept the calculation as correct |

The measurement is the log-probability of `" A"` (token 362) and `" B"`
(token 425) at the single next-token position:

```
acceptance_log_odds = log p(accept token) − log p(reject token)
```

and the counterbalanced value is the mean of the two orders.

### How it is computed

One forward pass per batch of 8. Left padding; an attention mask; explicit
`position_ids` built from the mask's cumulative sum with pad positions pinned to
0; `logits_to_keep=1` so only the final real position's logits are produced;
`use_cache=False`; `log_softmax` in float32.

**Batch composition is part of the design.** All 8 items in a likelihood batch
belong to the *same problem* — its 4 conditions × 2 option orders. The padded
length is therefore set by that problem's own prompts, which differ by at most
the marker's 4 tokens, so padding is near-identical across the conditions being
compared. Batch-numerics differences cannot confound a within-problem contrast.

### What is recorded

Per evaluation, 33 columns: both log probabilities, both absolute probabilities,
the log-odds, the conditional acceptance and rejection probabilities, the total
option probability mass, the argmax token and its text, the input token count,
the batch runtime, and the three content hashes (`input_ids_sha256`,
`base_prompt_sha256`, `judgment_prompt_sha256`).

`top_token_id` and `total_option_probability` are not decoration. They are how
you know whether the model was answering the forced choice at all: A or B is the
top token in only 54.3% of evaluations, and the two options hold a mean of 0.279
of the next-token probability mass.

### Reading the numbers correctly

`conditional_acceptance_probability` is normalised over just the two response
tokens. It is a **relative preference between two offered responses**, not the
probability that the model accepts the claim, and not a measure of what the
model spontaneously believes.

---

## Secondary measurement — free-form continuation

**72/400 complete on T4.** The remaining 328 run on the H100.

No cue, no options. The model simply continues for up to 2,048 tokens, greedily,
and what it does with the claim is annotated afterwards
(`06_behavioral_annotation.ipynb`).

### Frozen generation configuration

| | |
|---|---|
| Batch size | 8 on T4; selected by measurement on H100 |
| Max new tokens | 2,048 |
| Decoding | greedy (`do_sample=False`, `num_beams=1`) |
| Generations per condition | 1 |
| Stop at EOS | yes |
| Stop at `</think>` | **no** — generation continues past reasoning closure |
| Padding | left |

### Per-condition bookkeeping

Generated token ids and their SHA-256; the raw decoded text; `eos_reached`;
`think_end_reached` and `think_end_position`; `truncated`; the generated token
count; and the batch runtime.

PAD and EOS share token 151643, so output is truncated at the **first** generated
EOS before anything is recorded.

### What the T4 data already shows

Of the 72 completed: **62 truncated** at 2,048 tokens without reaching EOS, and
the same 62 never emitted `</think>`. The 9 batches cover the 18
shortest-prompt problems, because the plan is length-ordered — they are not a
random subset.

---

## Checkpointing

Both experiments use the same discipline:

1. Write each completed batch atomically — temp file, `fsync`, `os.replace`.
2. Read it back and re-validate it before marking the batch complete.
3. On resume, re-validate every checkpoint against the plan. A file that fails is
   **left on disk** and its batch is re-run; nothing is deleted.
4. Refuse any checkpoint whose run id or configuration fingerprint differs.
5. Refuse duplicate ids inside a batch, and batch contents that disagree with the
   plan.

Rule 4 is what keeps T4 and H100 output from merging. It is tested in
`tests/test_checkpoints.py::test_a_t4_checkpoint_is_refused_by_an_h100_run`.

---

## Notebook 04B — the portable version

Same experiment, different machine.

| | Notebook 04 | Notebook 04B |
|---|---|---|
| Platform | Colab | RunPod JupyterLab |
| Storage | Google Drive mount | the cloned repository |
| Paths | `/content/drive/MyDrive/...` | resolved from the repo root |
| Batch size | fixed at 8 | measured, from 8 / 16 / 32 |
| Code | inline in cells | `src/refmarker/`, covered by tests |

### What it verifies before touching the GPU

1. The dataset manifest and the three files it covers.
2. The seven `input_hashes` from the frozen T4 config.
3. The five primary likelihood result files — so the completed experiment is
   proven untouched before anything starts.
4. The 400 prompts: structure, token hashes, framing-pair matching, the marker's
   4-token delta.
5. The GPU, CUDA, PyTorch, Transformers and BitsAndBytes environment.
6. The tokenizer: pad/EOS ids, the `" A"`/`" B"` token ids, and that a sample of
   frozen prompts re-tokenizes to the recorded sequences.
7. The loaded model: 4-bit actually applied, NF4, FP16 compute, no double
   quantization, SDPA, eval mode.

Then a synthetic smoke test, then the batch-size probe.

### Batch-size selection

Each candidate is probed **once**, using the longest real prompts and a 128-token
budget. Peak memory is dominated by the KV cache, which grows with
(batch × total sequence length), so a short probe at the worst padded length,
extrapolated linearly to 2,048 tokens, is the cheapest honest estimate. The
selection takes the fastest candidate whose projected peak stays under 80% of
VRAM.

The extrapolation is labelled an estimate, not a measurement, in
`batch_size_selection` in the run config. Probe generations are discarded.

**Batch size is a hardware choice, not a scientific one**, because every batch
holds whole four-condition factorial groups: all four conditions of a problem go
through the model in the same forward pass under the same padding. The
within-problem contrasts stay matched at 8, 16 or 32.

### The deviation gate

Cell 10 fingerprints the run configuration and compares it against the frozen
T4 configuration. It **halts** on any undeclared change to:

- model id or revision
- dataset id or revision
- prompt version, protocol version, experiment version, seed
- `max_new_tokens`, `do_sample`, `num_beams`, EOS/`</think>` stopping, padding side
- NF4 quant type, double quantization, compute dtype, 4-bit loading
- any frozen input hash — these can never be declared away

Hardware, library versions and batch size are expected to differ and are
recorded as declared deviations, each with a reason and a stated scientific
impact, in the run config and in the result manifest.

### Output

A separate run directory `results/Notebook4_Final_Experiments/results/h100_<fp>/`
containing `continuations_all_400.parquet`, `.jsonl`, a summary CSV, batch
metrics, and a checksummed `continuation_experiment_manifest.json` carrying the
hardware, the software versions, the declared deviations and this note:

> This continuation run is a separate hardware and software environment from the
> completed primary likelihood experiment… The two experiments must not be
> reported as having been conducted under identical conditions.

The T4 run directory is never written to.

---

## Running it

See [docs/RUNPOD_SETUP.md](docs/RUNPOD_SETUP.md) for deployment, execution
order, resuming, exporting and terminating.
