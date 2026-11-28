# RunPod H100 setup and execution

Everything needed to run the secondary continuation experiment on a rented
GPU, from creating the Pod to terminating it without losing results.

---

## 1. Before you rent anything

Run these locally (PowerShell, from the repository root). They cost nothing and
they catch the problems that are expensive to discover on a paid Pod.

```powershell
python scripts\verify_repository.py     # frozen inputs and primary results
python scripts\freeze_annotation.py     # annotation rules frozen and unchanged
python -m pytest tests\ -q              # 167 CPU tests
```

All three must pass. `freeze_annotation.py` must report *Already frozen and
unchanged* — notebook 04B refuses to start if the annotation rules are not
frozen, because freezing them after seeing the output would make the rules a
function of the data.

Then push the repository to GitHub — **private**, for the licensing reasons in
the main README. The exact PowerShell sequence is in §9.

Confirm on GitHub that `results/Notebook4_Final_Experiments/prompts/` and
`results/Notebook3_Final_Dataset/` are present. The Pod needs them; without
them notebook 04B stops at the integrity check.

---

## 2. Create the Pod

In the RunPod console → **Pods** → **Deploy**:

| Setting | Value |
|---|---|
| GPU | **NVIDIA H100 SXM**, 80 GB VRAM |
| Count | **1** |
| Region | North America |
| Type | **On-Demand** (not Spot — Spot can be reclaimed mid-run) |
| Template | **RunPod PyTorch 2.8.0** (CUDA 12.8) |
| Container disk | **50 GB** or more |
| Volume disk | optional; see §7 |
| Expose | HTTP 8888 (JupyterLab) |

**On-Demand, not Spot.** A Spot Pod reclaimed mid-batch costs you the
in-progress batch. The checkpointing survives it, but the interruption is not
worth the saving at this scale.

### Cost, at \$4.39/hour for H100 SXM on-demand

**Measured on the Tesla T4**, from the 9 completed batches:

| | |
|---|---|
| Conditions completed | 72 of 400 |
| Tokens generated | 138,903 |
| Wall time | 78.8 min |
| Aggregate throughput | **29.4 tok/s** at batch size 8 (range 25.2–32.0) |
| Tokens per condition | 1,929 (86% hit the 2,048 budget) |
| **Projected tokens for all 400** | **≈ 772,000** |

The run time is therefore set by how much faster the H100 is. Taking the T4's
29.4 tok/s as the anchor:

| H100 aggregate throughput | Inference time | Inference cost |
|---|---|---|
| 3× T4 (88 tok/s) — pessimistic | 2.43 h | \$10.68 |
| 5× T4 (147 tok/s) — conservative | 1.46 h | \$6.41 |
| 8× T4 (235 tok/s) — likely | 0.91 h | \$4.00 |
| 12× T4 (353 tok/s) | 0.61 h | \$2.67 |
| 20× T4 (588 tok/s) — optimistic | 0.36 h | \$1.60 |

Add the non-inference GPU time, which you pay for regardless:

| Step | Time |
|---|---|
| `pip install` (cell 1) | 1–3 min |
| Model download, ~5 GB (cell 7) | 3–10 min |
| Cells 2–6, 8 (verification, tokenizer, smoke test) | 3–5 min |
| Batch-size benchmark (cell 9) | 2–5 min |
| Consolidation, export, verification (cells 13–15) | 5–10 min |
| **Setup + teardown total** | **0.25–0.55 h = \$1.10–2.40** |

**Plan for \$13. Expect \$5–9.**

| | |
|---|---|
| Conservative planning figure | **\$13** (3× speedup + slow setup) |
| Likely outcome | **\$5–9** |
| Hard ceiling before you should stop and reassess | **\$20** |
| Your stated budget | \$50 — comfortable headroom |

Notebook 04B prints a live cost line on every batch (`$sofar`, `$left`) and a
full breakdown when a session ends. Treat those numbers, not this table, as the
budget.

### The two-batch dry run, and the trap in it

Set `MAX_BATCHES_THIS_SESSION = 2` in cell 12 for the first session. It costs
roughly \$0.20–0.60 of inference and gives you a real per-batch figure.

**But batches 1 and 2 are the two fastest batches in the run.** The plan is
length-ordered ascending, so batch 1 has the shortest prompts (263 padded
tokens) and the last batch has the longest (2,692). Extrapolating linearly from
the first two batches **underestimates** the total.

You have a bracket, and you should use both ends:

| Anchor | What it measures | Bias |
|---|---|---|
| Cell 9's benchmark probe | longest prompts in the corpus, 128-token budget | **over**-estimates cost per token |
| The two-batch dry run | shortest prompts, full 2,048-token budget | **under**-estimates cost per token |

If the two agree within about 2×, the \$5–9 expectation holds. If the dry-run
figure alone already projects past \$15, stop and reassess rather than
continuing.

---

## 3. Clone the private repository securely

Open JupyterLab → Terminal.

**Create a fine-grained personal access token first**, on GitHub →
Settings → Developer settings → Personal access tokens → Fine-grained tokens:

- **Repository access:** Only select repositories → `pj-mohanty/ref_marker`
- **Permissions:** Contents → **Read and write** (write only if you intend to
  push results back from the Pod; otherwise Read-only)
- **Expiration:** 7 days — long enough for the run, short enough to matter if
  it leaks

Then, in the Pod terminal:

```bash
# 1. Cache the token in memory only, never on disk, and expire it in 10 hours
git config --global credential.helper 'cache --timeout=36000'

# 2. Read the token without it appearing in the shell history or on screen
read -s -p "GitHub token: " GH_TOKEN; echo

# 3. Clone. The token goes to git via stdin, not into the URL.
cd /workspace
git clone https://github.com/pj-mohanty/ref_marker.git <<EOF
pj-mohanty
$GH_TOKEN
EOF
cd ref_marker

# 4. Drop the variable from the shell
unset GH_TOKEN
```

If the heredoc form gives you trouble, the fallback is a one-off URL that you
then scrub immediately:

```bash
cd /workspace
git clone https://pj-mohanty:$GH_TOKEN@github.com/pj-mohanty/ref_marker.git
cd ref_marker
git remote set-url origin https://github.com/pj-mohanty/ref_marker.git   # scrub
git config --get remote.origin.url      # must print NO token
unset GH_TOKEN
history -c                               # clear shell history
```

**Rules, in order of how badly they bite:**

1. **Never paste a token into a notebook cell.** Notebook outputs are saved to
   disk and get committed. A token in cell output is a token in your git
   history.
2. After cloning, run `git config --get remote.origin.url` and confirm no
   token is embedded.
3. Revoke the token on GitHub once the run is finished, whatever else you do.

### Verify the clone

```bash
cd /workspace/ref_marker
python scripts/verify_repository.py      # must pass; proves the inputs arrived intact
ls results/Notebook3_Final_Dataset/screened_candidate_pool.parquet 2>/dev/null \
  && echo "present (not needed)" || echo "absent -- expected, and not needed"
```

The 62 MB candidate pool is deliberately `.gitignore`d and **is not required**
by notebook 04B. The notebook reads only the frozen prompts, plans, configs and
manifests, all of which are committed.

### Optional: pre-fetch the model

The weights (~5 GB) download on first use inside cell 7. Fetching them first
separates download time from inference time:

```bash
pip install -q huggingface_hub
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    revision="916b56a44061fd5cd7d6a8fb632557ed4f724f60",
)
PY
```

---

## 4. Execution order

Open `04B_runpod_continuations.ipynb` in JupyterLab and run the cells in order.

| Cell | What it does | Stops the run if |
|---|---|---|
| 1 | Install pinned dependencies (not torch) | install fails |
| 2 | Resolve repository paths | `src/refmarker` not found |
| 3 | **Verify every frozen input** | any checksum differs |
| 4 | Verify the 400 prompts and token hashes | any structural check fails |
| 5 | GPU / CUDA / library environment | no CUDA, or no bitsandbytes |
| 6 | Tokenizer, label token ids, re-tokenization | ids differ from the T4 run |
| 7 | Load the quantized model | quantization did not apply |
| 8 | Synthetic inference smoke test | generation is broken |
| 9 | Batch-size probe at 8 / 16 / 32, and selection | none fits in memory |
| 9b | Select batch size | — |
| 10 | Freeze and fingerprint the run config | any **undeclared** change |
| 11 | Build the plan, recover checkpoints | a sequence hash mismatches |
| 12 | **Run the experiment** | any batch raises |
| 13 | Consolidate 400 results, write the manifest | — |
| 14 | Re-verify the primary experiment is untouched | it changed |
| 15 | Build the export archive and print its checksum | — |

Cells 1–11 take a few minutes, mostly the model download. Cell 12 is the run.

### What the notebook will not let you do

Cell 10 compares the frozen configuration against the T4 run and **stops** on
any undeclared change to the model, its revision, the dataset, the prompts, the
seed, the decoding strategy, the generation budget or the quantization recipe.
Hardware, library versions and batch size are expected to differ and are
recorded as declared deviations with a stated scientific impact.

If you genuinely need to change something, declare it in the `deviations` list
with a reason. Do not remove the check.

---

## 4b. Monitoring the run

### GPU memory and utilisation — JupyterLab terminal

```bash
watch -n 5 nvidia-smi

# or a compact rolling log you can leave running
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw \
           --format=csv -l 10 | tee /workspace/gpu.log
```

What healthy looks like at batch 16–32 on an 80 GB H100:

| | |
|---|---|
| Memory used | well under 64 GB — the notebook's own safety budget is 80% of VRAM |
| GPU utilisation | high and steady during a batch |
| Brief dips | normal, between batches while the checkpoint is written and fsynced |
| Memory creeping up batch over batch | **not** normal — the plan is length-ordered so padding grows, but if it approaches 64 GB, stop after the current batch |

### Progress, throughput, checkpoints and cost — cell 12b

Cell 12b is read-only. Run it in a **second notebook** while the run is going,
or after interrupting. It prints batches done, conditions done, mean
seconds-per-batch, mean tok/s, peak reserved GiB, the padded-input range,
GPU-time-so-far in dollars, and a dollar ETA for what remains. It also reports
any quarantined checkpoints.

```python
monitor()                      # current run
monitor(hourly_usd=4.39)       # with your actual rate
```

### Checkpoints — terminal

```bash
cd /workspace/ref_marker/results/Notebook4_Final_Experiments
ls results/h100_*/continuations/batch_*.json | wc -l    # batches on disk
cat checkpoints/h100_*/continuation_progress.json | python -m json.tool | head -20
ls results/h100_*/continuations/_quarantine/ 2>/dev/null   # empty is good
```

### Cumulative cost

Two independent sources, and they should agree:

1. **The notebook's own figure** — cell 12's postfix (`$sofar`, `$left`) and
   the end-of-session breakdown. This counts GPU *inference* time only.
2. **The RunPod console** — Billing shows actual Pod uptime, which includes
   every minute the Pod existed, idle or not.

The console figure is the one you are charged. It will exceed the notebook's,
because the notebook does not count the time you spend reading output. Close
the loop by terminating promptly when the run finishes.

---

## 4c. The two-batch run, then the rest

This is the recommended sequence, and it is a single notebook with one value
changed between runs.

**Session A — two batches**

1. Run cells 1–11.
2. In cell 12, confirm `MAX_BATCHES_THIS_SESSION = 2` (this is the committed
   default) and run it.
3. Read the cost block it prints at the end: per-batch minutes, per-batch
   dollars, projected total.
4. Note the `run id` and `fingerprint` it prints. Write them down.
5. Optionally run cell 12b to see the same numbers from disk.

**Decide.** If the projection is inside your budget, continue. If the dry-run
figure alone projects past \$15, stop — the projection is already optimistic,
because batches 1 and 2 have the shortest prompts in the run.

**Session B — everything else**

1. Set `MAX_BATCHES_THIS_SESSION = None` in cell 12.
2. If the kernel is still alive, just run cell 12 again. If the kernel died or
   the Pod restarted, run cells 1–11 first, then cell 12.
3. Cell 11 will report 2 completed and the rest pending, and will print the
   same run id and fingerprint as session A.
4. Run cells 13–15.

**Why the fingerprint cannot change between the two sessions.** It is a
SHA-256 over the canonical JSON of the run configuration, excluding the run id,
the fingerprint itself and the creation timestamp. Nothing in it depends on
session boundaries, elapsed time or how many batches have been done. The batch
plan is likewise a pure function of the frozen prompts and the batch size, with
no random seed. So session B produces the same run id, writes into the same run
directory, and its checkpoints validate against session A's.

The one way to change it is to change the experiment — a different batch size,
a different library version, different hardware. If that happens, cell 10 will
produce a different fingerprint, session A's checkpoints will be refused rather
than silently merged, and you will see it immediately in cell 11.

Verified by `tests/test_deployment_readiness.py::test_limited_session_then_resume_keeps_the_same_fingerprint`,
which runs the full two-session sequence and asserts no condition is lost or
repeated.

---

## 5. Resuming an interrupted run

The Pod died, the browser tab closed, you stopped after two batches — all the
same procedure.

1. Reconnect to JupyterLab (if the Pod was only *stopped*, restart it; if it was
   *terminated*, the disk is gone and you restore from your export).
2. Run cells 1 through 11 again. Cell 11 re-validates every checkpoint on disk
   and prints what is complete and what is pending.
3. Run cell 12. Completed batches are skipped.
4. Run cells 13–15.

What recovery guarantees:

- Each batch is written atomically (temp file → `fsync` → `os.replace`), read
  back and re-validated before it counts as done, so a half-written file is
  never trusted.
- A checkpoint that fails validation is **moved to
  `continuations/_quarantine/`** with a `.reason.json` sidecar, *before* its
  batch is re-run. Nothing is ever deleted, and the regenerated batch cannot
  overwrite the original bytes. The quarantine directory sits outside the
  `batch_*.json` glob, so a quarantined file is never picked up as a result.
- A checkpoint from a different run id or configuration fingerprint — including
  the T4 run — is refused outright, so results from two machines can never be
  silently merged.
- Conditions cannot be duplicated or dropped: the plan is re-derived
  deterministically and every batch's contents are matched against it.
- Before consolidating, `manager.reconcile()` cross-checks the files on disk
  against the plan and against the completion set, and **refuses** if it finds
  a valid batch file that is not counted complete, a completed batch whose file
  has gone missing, or an orphan file from a different batch size. This is the
  guard against silently losing finished work.

If cell 11 reports checkpoints that failed validation, read the reason it prints
before re-running. A validation failure after a clean shutdown means something
is wrong beyond an interruption — inspect the quarantined file.

---

## 6. Exporting results — do this before terminating

**A Pod's container disk is destroyed on termination. There is no undo.**

### Route A — push to GitHub (simplest)

```bash
cd /workspace/ref_marker
git add results/Notebook4_Final_Experiments/results/h100_*/ \
        results/Notebook4_Final_Experiments/checkpoints/h100_*/ \
        results/Notebook4_Final_Experiments/configs/h100_*
git -c user.name="Your Name" -c user.email="you@example.com" \
    commit -m "H100 continuation experiment results"
git push origin main
```

Then **open the commit on GitHub and confirm the files are there.** A push that
printed no error is not the same as a push you have verified.

### Route B — download the archive

Cell 15 builds `/workspace/<run_id>.tar.gz` and prints its SHA-256. Right-click
it in the JupyterLab file browser → Download. Locally:

```bash
sha256sum <run_id>.tar.gz      # must match what cell 15 printed
tar -xzf <run_id>.tar.gz -C /path/to/ref_marker
python scripts/verify_repository.py
```

### Route C — network volume

If you created the Pod with a network volume at `/runpod-volume`, copy the run
directory there. A network volume survives termination, but it is billed
separately.

---

## 7. Termination checklist

Work down this list. Do not skip a line.

- [ ] Cell 13 printed `continuation_experiment_complete` with 400/400.
- [ ] Cell 13's manifest re-verification printed `OK`.
- [ ] Cell 14 passed — the primary likelihood experiment is byte-for-byte
      unchanged.
- [ ] Results are off the Pod: the commit is **visible on GitHub**, or the
      archive downloaded **and its checksum matches**.
- [ ] If you cloned with a token in the URL:
      `git remote set-url origin https://github.com/<you>/ref_marker.git`
- [ ] In the RunPod console: **Terminate** the Pod.

**Stop vs Terminate.** Stopping keeps the disk and keeps billing you for it.
Terminating releases it and destroys the container disk. Once your results are
safely off the Pod, terminate.

---

## 8. Windows / PowerShell: review, stage, commit, push

Run from the repository root, `C:\fall26\nlp\Assignments\ref_marker`.
PowerShell 5.1 has no `&&`, so these are separate statements.

### 8.1 Pre-flight

```powershell
cd C:\fall26\nlp\Assignments\ref_marker

python scripts\verify_repository.py
python scripts\freeze_annotation.py
python -m pytest tests\ -q
```

All three must pass before anything is staged.

### 8.2 Review what will be committed

```powershell
# Current state. The remote already exists -- do NOT run `git remote add`.
git remote -v
git status --short
git log --oneline -3

# Capture the dry run into a variable first. Piping a native command straight
# into Select-Object -First terminates it early and PowerShell reports a
# non-zero exit code, which is confusing rather than meaningful.
$adds = git add -A --dry-run
Write-Output "files that would be added: $($adds.Count)"
$adds | Select-Object -First 40

# Confirm the 62 MB candidate pool is ignored
git check-ignore -v results\Notebook3_Final_Dataset\screened_candidate_pool.parquet

# Size review: the largest files, and the total
$paths = $adds | ForEach-Object { ($_ -split "'")[1] } |
         Where-Object { Test-Path -LiteralPath $_ -PathType Leaf }
$paths | ForEach-Object { Get-Item -LiteralPath $_ } |
  Sort-Object Length -Descending | Select-Object -First 5 `
    Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
$total = ($paths | ForEach-Object { (Get-Item -LiteralPath $_).Length } |
          Measure-Object -Sum).Sum
Write-Output "total MB: $([math]::Round($total/1MB,1))"

# Review the one modified tracked file
git diff README.md
```

Expected on a clean checkout: **314 files, about 32 MB**, largest file
`final_400_prompts.jsonl` at ~7 MB, and `check-ignore` reporting
`.gitignore:107` for the candidate pool.

### 8.3 Credential scan

```powershell
$pattern = 'hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|EC|DSA|PGP) PRIVATE KEY'
Get-ChildItem -Recurse -File -Exclude *.parquet,*.pptx |
  Where-Object { $_.FullName -notmatch '\\\.git\\' } |
  Select-String -Pattern $pattern |
  Select-Object Path, LineNumber

# Confirm no token is embedded in the remote URL
git config --get remote.origin.url
```

Both should produce nothing of concern. The remote URL must be
`https://github.com/pj-mohanty/ref_marker.git` with no `user:token@` prefix.

### 8.4 Stage

`git add -A` is correct here and covers everything, including the two
previously untracked notebooks `03_final_dataset.ipynb` and
`04_final_experiments.ipynb`. The explicit form is given underneath if you
prefer to see every path.

```powershell
git add -A
git status --short
```

Explicit alternative:

```powershell
git add .gitignore README.md README_Notebook03.md README_Notebook04.md
git add requirements-runpod.txt requirements-analysis.txt
git add 03_final_dataset.ipynb 04_final_experiments.ipynb
git add 04B_runpod_continuations.ipynb 05_analysis.ipynb 06_behavioral_annotation.ipynb
git add src\ tests\ scripts\ docs\ results\
git status --short
```

Either way, confirm before committing:

```powershell
git diff --cached --stat | Select-Object -Last 5
git diff --cached --name-only | Measure-Object -Line
```

### 8.5 Commit

```powershell
git commit -m @'
Add RunPod continuation pipeline, analysis, and behavioural annotation

- src/refmarker: portable paths, integrity, config fingerprinting, prompts,
  inference, checkpointing, consolidation, annotation, statistics, figures
- 04B_runpod_continuations.ipynb: H100 continuation experiment, no Colab
- 05_analysis.ipynb: prespecified statistical protocol and figures 1-7
- 06_behavioral_annotation.ipynb: deterministic behavioural annotation
- tests/: 167 CPU tests; scripts/: repository and annotation verification
- docs/: audit, RunPod setup, annotation rubric, reproducibility, inventory
- Freeze annotation rules before H100 inference (annotation_config_v1.json)
'@
```

### 8.6 Confirm the repository is private, then push

**Before pushing**, open `https://github.com/pj-mohanty/ref_marker/settings`
and confirm the repository is **Private**. The dataset licence is unresolved
and the committed files contain third-party reasoning-trace excerpts.

```powershell
git push origin main
git log --oneline -1
git status --short          # should be clean
```

Then verify on GitHub that `results/Notebook4_Final_Experiments/prompts/`
and `results/Notebook3_Final_Dataset/` arrived.

### 8.7 After the H100 run, pull the results back

If you pushed from the Pod:

```powershell
cd C:\fall26\nlp\Assignments\ref_marker
git pull origin main
python scripts\verify_repository.py
```

If you downloaded the archive instead:

```powershell
# Verify the checksum printed by cell 15
Get-FileHash -Algorithm SHA256 $HOME\Downloads\h100_*.tar.gz

tar -xzf $HOME\Downloads\h100_<fingerprint>.tar.gz -C C:\fall26\nlp\Assignments\ref_marker
python scripts\verify_repository.py
```

---

## 9. If something goes wrong

**CUDA out of memory in cell 12.** The probe in cell 9 underestimated. Re-run
cells 9–12 with `CANDIDATE_BATCH_SIZES = [8]`. Completed batches are kept, but
note in your write-up that the run used more than one batch size — batch
composition affects numerics, though every factorial group still shares a
forward pass.

**Cell 3 or 4 fails.** A frozen input differs from the checksum recorded by the
Colab run. Do not proceed. Re-clone from a clean checkout and compare; something
was modified after the primary experiment ran.

**Cell 7 fails on quantization.** The image's `bitsandbytes` may not match its
CUDA runtime. Check `python -c "import bitsandbytes"` in a terminal. Do **not**
switch to 8-bit or full precision to get past it — that changes the experiment.
Fix the library, or declare the change explicitly in cell 10's `deviations`.

**Cell 10 refuses to continue.** It found an undeclared change to the
experiment. Read what it printed. Either fix the configuration or declare the
difference with a reason and a stated scientific impact.

**Generation is much slower than the probe suggested.** Expected: the plan is
length-ordered, so later batches have longer prompts and larger KV caches. The
probe deliberately used the longest prompts, so the early batches should beat
it and the late ones approach it.
