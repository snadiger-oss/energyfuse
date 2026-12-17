# EnergyFuse — Energy-Efficient Execution Planner for GPU Inference

CSE 585 research project · [Architecture](docs/ARCHITECTURE.md) · [Paper evidence](results/paper) · [Case manifest](results/paper/cases.json)

Compiling an entire neural network component together can save launches while changing which kernels the compiler selects. EnergyFuse measures the trade-off on the target GPU. For a fixed input signature it searches stage groupings and launch strategies, compares them with four native torch.compile modes, and caches a verified deployment decision. A native mode can win.

## Inspect the paper without a GPU

Use Python 3.11 on Linux. A shallow checkout avoids downloading historical experiment revisions. Run all commands from the repository root after cloning.

```bash
git clone --depth 1 https://github.com/snadiger-oss/efficientfuse.git
cd efficientfuse
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[analysis,test]'
python experiments/audit.py
python experiments/ablation.py
```

The audit replays selection from saved windows, checks the paired intervals and prints every deployment. The ablation emits 64 contrasts as CSV. Both also work with just Python and `PYTHONPATH=src`. To redraw the PDFs and PNGs beside the tables, run the following commands in a disposable checkout if you want to retain the original PDFs. The portable renderers use built-in fonts and redraw the break-even chart from the saved slopes.

```bash
python results/paper/figures/plot_figures.py
python results/paper/ablation/presentation.py
python results/paper/alternatives/plot_figures.py
```

### A40 findings

| Evaluation | Result |
|---|---|
| [16 shapes across 12 components](results/paper/figures/01_stock_comparison.pdf) | EnergyFuse won 13, native torch.compile modes won 3. Runtime eligibility decided 11 EnergyFuse wins and paired energy decided 2. |
| Winning cases | Median GPU energy saving 32.7%, median runtime reduction 60.2%. Gemma 2 sampling at batch 1 saved 74.4%. |
| All deployments | Median GPU energy saving 28.9%, counting native deployments as zero. |
| [Grouping](results/paper/figures/02_split_vs_whole.pdf) and [input shape](results/paper/figures/03_input_shape_and_plan_selection.pdf) | All 13 wins used replay. Twelve split the component. GPT-2 MLP decode at batch 32 used one group. |
| [Ablation](results/paper/ablation/grouping_replay_ablation.pdf) | One group with replay accounted for over half the saving in 10 wins. With replay fixed, splitting helped in at least 9/10 rounds for 9/16 cases, including two descriptive cuts outside the latency budget. ResNet-18 batch 8 saved 30.8%. |
| [GPT-2 block at 256 tokens](results/paper/figures/04_calibration_break_even.pdf) | 838.8 kJ calibration divided by 23.40 mJ saved per call projects break-even at 35.85 million calls under unchanged conditions. |
| [Separate paired comparisons](results/paper/alternatives/05_06_alternative_execution.pdf) | EnergyFuse saved 6.8% against TensorRT on ResNet-18. GPT-2 MLP saved 1.4% in the median, inconclusive at 6/10. Against our single Triton kernel it saved 85.6% and reduced runtime 87.3%. |

## GPU setup and compilation

Use one exclusively reserved BF16 NVIDIA GPU with CUDA Graph support, a compatible driver, NVML cumulative energy access, CUPTI and a C++ compiler. The paper used NVIDIA A40 GPUs. The alternative benchmarks enforce A40 and Exclusive_Process mode. The measured environment used Python 3.11, GCC 13.2, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, Triton 3.9.0 and nvidia-ml-py 13.615.71. Install the CUDA build appropriate to your machine. The following commands target the measured CUDA 13.2 stack in the activated environment. Use a C++20-capable compiler. On Great Lakes load GCC before running tests, compiling or submitting jobs.

```bash
module load gcc/13.2.0
export CC="$(command -v gcc)" CXX="$(command -v g++)"
```

Install the GPU dependencies on a networked host.

```bash
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -e '.[catalog,analysis,test]' transformers==5.24.1 diffusers==0.43.0 accelerate==1.16.0 nvidia-ml-py==13.615.71
python -m pytest -q tests/unit
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HF_HUB_CACHE="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
```

No separate build step is needed. Inductor and Triton compile kernels at first use. Keep writable disk space for compiler caches, checkpoints and reports. A different compiler version can change graph fingerprints, numerical results and kernel choices.

### Small example and cache reuse

C03 runs Gemma 2 sampling on generated logits without model weights. The first command checks the CPU input hash. Run the next two on the same exclusive GPU in separate processes. Even this small search took about 24 minutes on A40.

```bash
python experiments/study.py C03 download
python experiments/study.py C03 calibrate --output runs/example
python experiments/study.py C03 reuse --output runs/example
```

Calibration writes a decision under `runs/example/C03/` and screening, validation and decision JSON under `calibration/<run>/`. Reuse disables calibration on a miss, rebuilds exactly one route with current weights and checks eager agreement and changed inputs. A cache miss can indicate a different GPU, model, shape or compiler. Choose a new output root for recalibration.

### Prepare models and reproduce the study

The [manifest](results/paper/cases.json) maps IDs to catalog workloads, shapes, pinned Hugging Face revisions or torchvision weights, hashes and search budgets. Download on a networked CPU host with shared storage before using offline nodes. Each case loads its model in a separate process. C07 is absent from the paper set.

```bash
bash experiments/run.sh download
export HF_HUB_OFFLINE=1
python experiments/study.py C12 calibrate --output runs/resnet
python experiments/study.py C12 reuse --output runs/resnet
python experiments/ablation.py --case C12 --runs runs/resnet
```

For all 16 cases on one GPU, use the following commands. Archived calibrations totaled 13.07 GPU-hours, excluding model preparation and reuse. The ablation reads the same ten fresh validation rounds for one group and the paper's fixed split, each with direct launches and explicit replay. C13 and C16 retain descriptive historical cuts. Figure 2 uses direct launches for C15.

```bash
bash experiments/run.sh runs/full
python experiments/ablation.py --runs runs/full > runs/full/ablation.csv
```

### Great Lakes Slurm

From the activated environment on shared storage, set your allocation account when prompted. The Great Lakes spgpu partition provides whole A40 GPUs. Reserve one GPU per task. Submit the array once after downloading weights. Each task runs calibration and reuse for one case. Adjust partition, memory and wall time to your allocation.

```bash
read -rp 'Slurm account: ' ACCOUNT
sbatch --account="$ACCOUNT" --partition=spgpu --gres=gpu:1 --mem=32G --cpus-per-task=1 --time=04:00:00 --array=0-15%1 --export=ALL experiments/run.sh runs/slurm
```

After the array completes, run `python experiments/ablation.py --runs runs/slurm`. Within an existing exclusive allocation use `srun --ntasks=1 --gres=gpu:1 python experiments/study.py C05 calibrate --output runs/slurm-example` for a single case.

### TensorRT, megakernel and profiling

The standalone GPT-2 MLP comparison needs only the GPU setup and C05 weights. It builds the archived grouping from source and verifies the single-kernel trace. No prior calibration or serialized engine is required.

```bash
python experiments/benchmark.py C05 runs/mega --mega-only
```

Install optional TensorRT 10.16.1.11 for the two fresh comparisons. C05 includes the megakernel in the same schedule. C12 builds the ResNet-18 block. Each output directory must be new. Inspect `summary.json`, `paired_effects.csv`, `paired.json` and `candidates.json` there.

```bash
python -m pip install tensorrt-cu13-bindings==10.16.1.11 tensorrt-cu13-libs==10.16.1.11
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$site/tensorrt_libs:$site/nvidia/cu13/lib:$site/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python experiments/benchmark.py C05 runs/trt-mlp
python experiments/benchmark.py C12 runs/trt-resnet
```

Optional Nsight Compute profiling requires permission to read hardware counters. Run separately from timing and energy measurement.

```bash
ncu --profile-from-start off --graph-profiling node --clock-control none --cache-control none --nvtx --csv --page raw --print-units base --metrics dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread,launch__shared_mem_per_block_allocated,sm__warps_active.avg.pct_of_peak_sustained_active --log-file counters.csv python experiments/profile_c05.py runs/profile
```

## Method and repository map

- [src/efficientfuse](src/efficientfuse) contains the public `prepare` API, catalog, capture, partition enumeration, compiler, execution, measurement and planner. [experiments](experiments) contains the paper drivers. [scripts](scripts) supplies shared comparison helpers and earlier studies. [tests](tests) covers planner, compiler and measurement behavior.
- EnergyFuse enumerates contiguous stage groups, compiles each independently and tests direct launches and explicit CUDA Graph replay. The standardized epilogue policy allows `ATEN,TRITON` where applicable. Native torch.compile modes are `default`, `reduce-overhead`, `max-autotune` and `max-autotune-no-cudagraphs`.
- Three screening rounds freeze the lowest-energy eligible route per family within 5% of the fastest median runtime overall. Ten fresh full-set rounds recompute eligibility. When both finalists qualify, the second and ninth ordered paired savings bound a conservative 95% interval. A crossing of zero favors the eligible native fallback. The comparison tables separately freeze native speed and energy references within the native family.
- [windows.csv](results/paper/windows.csv) records synchronized timing windows and separate whole-GPU NVML counter deltas with call counts. Divide mJ by energy calls and seconds by timing calls. Windows last at least three seconds. Positive saving favors EnergyFuse. The study uses BF16 and eager checks with absolute and relative tolerances of 0.02. Shared GPUs, unavailable counters or failed trace checks invalidate qualification.
- [figures](results/paper/figures) contains summaries and pairs. [ablation](results/paper/ablation) includes configurations, matched rounds, kernel checks and the decomposition of deployment savings. [alternatives](results/paper/alternatives) contains separate paired readings, engine build costs, kernel counts and profiling counters. Historical results elsewhere in the repository are excluded from these statistics. Internal CSV identifiers retain their original spelling for compatibility.
