# ATFormer

ATFormer is a set of 8-bit (FP8 E4M3) CUDA kernels for training a transformer on the NVIDIA H100, together with a
learned tuner for them. Every kernel has knobs (its tile sizes, its pipeline stages, its cluster size, how many blocks
it launches), and the fastest setting of those knobs changes with the size of the matrices it multiplies. Instead of
timing every setting at every size, the tuner times a sample of settings, trains a small transformer on the times, and
uses that model to predict how fast any setting runs, including at sizes it was never timed at.

The cost model is itself trained with the same kind of 8-bit kernels it tunes: its products run on the tensor cores in
FP8, and AdamW keeps its moments in 8 bits.

> **Status.** The kernels for the forward and input_grad products are written, and the tuner is complete for them.
> One kernel, `qkv`, has been built and trained so far: see [Results](#results). Each of the others needs its entry
> written, then a build and a run. The model has since changed: a setting's row now holds what its build, its run and
> its profile tell about it, and the model predicts all of it. The new model compiles with CUDA 12.8, the training
> program and a copy of `attention_output_8bit_baseline` linked into its timing program alike, but has not run on a
> GPU yet.

## Contents

- [Results](#results)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How the tuner works](#how-the-tuner-works)
  - [The pipeline](#the-pipeline)
  - [Diagrams](#diagrams)
  - [Kernels](#kernels)
  - [Knobs](#knobs)
  - [The data set](#the-data-set)
  - [Building the copies the data set uses](#building-the-copies-the-data-set-uses)
  - [Timing a setting](#timing-a-setting)
  - [Scores and the FP8 peak](#scores-and-the-fp8-peak)
  - [The cost model](#the-cost-model)
  - [Training](#training)
  - [Validation](#validation)
  - [Saving the model](#saving-the-model)
- [Using a trained model](#using-a-trained-model)
- [Reading the log](#reading-the-log)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Adding a kernel](#adding-a-kernel)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

## Results

The first run trained the cost model for `qkv`, a linear layer's forward (m = 16,384 rows), on an H100 PCIe (114 SMs,
top SM clock 1,755 MHz), with the SM clock left free. It ran the model as it was then, which read only the knobs and
predicted one score a setting. The run was stopped after step 520 of 3,853, when the machine was
turned off; the numbers below are from that part of it.

| Step | Train loss | Validation loss | Model's pick | Batch's best | Batch's median |
| ---: | ---------: | --------------: | -----------: | -----------: | -------------: |
|  100 |     0.0513 |          0.0366 |  27.3 % peak |  28.9 % peak |    13.9 % peak |
|  200 |     0.0250 |          0.0281 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  300 |     0.0147 |          0.0247 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  400 |          — |          0.0112 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  500 |     0.0084 |          0.0259 |  28.9 % peak |  28.9 % peak |    13.9 % peak |

The validation shape is m 16,384, n 4,736, k 832, which the model never trained on. From step 200 on, the setting the
model ranks first among the 256 validation settings is the fastest one of them, about twice as fast as a typical
(median) setting. The best setting there reaches only 28.9 % of the peak because k is short (832): each output tile's
sum is short, so loading tiles and writing the output take a large share of the time.

The loss is the mean squared error of the score ln(TFLOP/s / peak); a loss of 0.01 is a typical error of about 10 % in
the predicted speed. The validation loss moves from check to check because the learning rate is at its peak (1e-3)
over these steps; the cosine brings it down over the rest of the run.

Timing dominated that run: each step timed 256 settings, 13 runs each, in about 6 s, while the model's own step took
about 3 ms, so the whole 3,853-step run would have taken about 6½ hours on one H100 PCIe. Training settings are now
timed with one run each, which shortens the timing; by how much is not yet measured.

## Requirements

| What | Version used | Why |
| --- | --- | --- |
| NVIDIA H100 (SXM, PCIe or NVL) | H100 PCIe 80 GB | The kernels use WGMMA, TMA and clusters, which need `sm_90a`. |
| Linux | Ubuntu | The builder runs shell commands; the programs run from the repository's root. |
| CUDA toolkit | 12.8 | `nvcc` builds the kernels, the timing program and the training program. At least 12.5, for `cudaGetDriverEntryPointByVersion`; 12.5's `ptxas` crashes on 22 of `attention_output_8bit_baseline`'s copies, which 12.8 builds. The timing program links NVML's stub from the toolkit. |
| Nsight Compute | the toolkit's `ncu` | Profiles each setting that ran. Reading the GPU's counters needs root, or the driver's `NVreg_RestrictProfilingToAdminUsers=0`. |
| NVIDIA driver | 535 or later | NVML's `nvmlDeviceGetCurrentClocksEventReasons`, which tells why the GPU holds its clocks back. |
| A C++17 compiler and make | g++, GNU make | Build and run the host programs and the test. |
| CPU cores | 28 | The build runs one nvcc per core; fewer cores only make it slower. |
| Disk | about 3 GB free | The 2,560 object files of one kernel's build, and its data set (78 MB). |

There is nothing to install besides these: the one third-party library, nlohmann/json, is in `third_party/`.

## Quick start

From the repository's root, on a machine with an H100:

```sh
export PATH=/usr/local/cuda/bin:$PATH

# 0. Check dictionary.json against the configs and profile_config.json (a second).
make test

# 1. Write the data set: 3,000 settings of the kernel, each knob's value picked by its probability (a second).
#    Each run picks anew: with build_mode data_set, build again after it.
make data

# 2. Build the kernel's copies, all 2,560 by default (build_mode in tuner/config.h), and link the program.
make build

# 3. Time and profile settings and train the cost model (hours), in a session that outlasts the connection.
mkdir -p logs
tmux new-session -s qkv "make train 2>&1 | tee logs/qkv_train.log"
```

Each target compiles the program it runs into `build/` first: `make train` builds the training program,
`build/train_cost_model`, when it changed. `make relink` links the kernel's timing program again after a change to
`tools/time_kernel_settings.cu` alone, and `make clean` deletes `build/`.

Reattach to the run with `tmux attach -t qkv`. The model is saved to `models/qkv_8bit_baseline/` every 500 steps and
at the end. To tune another kernel, change `built_kernel_name` in `tuner/config.h` and run the steps again: the
Makefile reads the kernel's name from there.

What each step prints:

```text
$ make test
ok: dictionary.json fits the 15 kernels' knobs and profile_config.json, every token is used and the ids have no gap

$ make data
data set: data/qkv_8bit_baseline.csv

$ make build
2560 copies built, 0 failed
program: build/qkv_8bit_baseline/qkv_8bit_baseline
```

The training program's log is described in [Reading the log](#reading-the-log).

## How the tuner works

### The pipeline

```text
 kernels_build_config.json     data_set_config.json        dictionary.json            profile_config.json
 (each knob: compiled           (each knob's values)       (a token id for each       (the ncu metric of
  or launched)                         │                     kernel, knob value         each profiled number)
        │                              │                     and field)                        │
        ├──────────────┬───────────────┤                            │                          │
        ▼              ▼               ▼                            │                          │
  build_kernel   (compiled knobs)  write_data_set                   │                          │
  one object file per                3,000 settings, by probability │                          │
  compiled combination,              data/<kernel>.csv              │                          │
  its ptxas report in its log               │                       │                          │
        │                                   ▼                       ▼                          ▼
        ▼                         build/train_cost_model, the training program ──────────────────────┐
  build/<kernel>/<kernel>         (train_cost_model.cu)                                              │
  the timing program,  ◄ a setting ─ for each step:                                                  │
  run as a worker      ─ its time ►    read the next rows until 256 are timed                        │
  (time_kernel_settings.cu);  and      profile the batch's settings that ran                         │
  a new one after a crash;    the      turn each setting's row into tokens                           │
  once more, under ncu, as    GPU's    one training step of the cost model on them                   │
  the profile worker          state  every 100 steps: measure the validation batch                   │
                                     every 500 steps: save models/<kernel>/  ◄───────────────────────┘
```

Four programs do the work, each a single source file:

| Program | Source | Runs on | Does |
| --- | --- | --- | --- |
| `write_data_set` | `tools/write_data_set.cpp` | CPU | Writes the kernel's data set of settings. |
| `build_kernel` | `tools/build_kernel.cpp` | CPU, every core | Builds the kernel's copies, one for each combination of its compiled knobs `build_mode` asks for, and links them with the timing program. |
| `<kernel>` (the timing program) | `tools/time_kernel_settings.cu` | GPU | Runs as the training program's worker: makes the kernel's inputs once, then times each setting it is sent and sends back how its run ended and the GPU's state after it. Run under `ncu`, it is the profile worker too. |
| `train_cost_model` (the training program) | `tools/train_cost_model.cu` | GPU | Times and profiles settings through the timing program, trains the cost model on them, validates and saves it. |

### Diagrams

Each main flow is drawn as a UML 2.5 activity diagram in `docs/`, written in PlantUML, with the SVG it renders beside
it. A file's number is its place in the reading order. Start with 0, the whole tuner: each of its steps carries the
number of the diagram that draws it. A diagram of a step inside another adds a part to its number: 4.1 draws one step
of 4.

![The tuner, from make test to a trained model](docs/0_pipeline_activity_diagram.svg)

| Number | Diagram | Draws |
| --- | --- | --- |
| 0 | [The tuner](docs/0_pipeline_activity_diagram.svg) | The five steps in order, and how `build_mode` orders `make data` and `make build`. |
| 1 | [make test](docs/1_test_dictionary_activity_diagram.svg) | The check of `dictionary.json` against the configs. |
| 2 | [make data](docs/2_write_data_set_activity_diagram.svg) | How the data set's settings are picked, each knob's value by its probability. |
| 3 | [make build](docs/3_build_kernel_activity_diagram.svg) | Which copies are built, how they build at once, and the link. |
| 4 | [make train](docs/4_train_cost_model_activity_diagram.svg) | The training loop: timing and profiling a batch, a training step, validation and saving. |
| 4.1 | [Timing a setting](docs/4_1_time_kernel_setting_activity_diagram.svg) | One setting sent to the timing worker and its time and the GPU's state read back: each way it can fail and be trained on, the one way it is skipped, and the new worker after a crash. |
| 5 | [python/cost_model.py](docs/5_cost_model_activity_diagram.svg) | Loading a saved model and ranking the settings for a shape. |

How to read them:

- a black dot is where the run starts, and a ringed dot where it ends;
- a rounded box is one step, the function that does it in monospace below it;
- a square box is data passed from one step to the next, or a result the flow ends with;
- a diamond is a decision, each way out with its guard in brackets (`[all]`, `[yes]`);
- two thick bars hold steps that run at the same time (a fork and a join);
- a yellow note names the files a step reads or writes;
- a frame holds a part drawn once because several steps run it.

After changing a flow, change its `.puml` in the same commit and render its SVG again, with `plantuml -tsvg
docs/<diagram>.puml` (which needs Java), or in VS Code with the PlantUML extension: Alt+D previews the diagram, and
"PlantUML: Export Current Diagram" writes the SVG.

### Kernels

The kernels are in two folders, kept apart by what runs them. `kernels/` holds the cost model's own layers, which its
training runs (attention, layer norm, GELU, the loss, AdamW). `target/` holds the kernels the tuner tunes: nanochat's
15 production kernels, copied as they are from its main branch (`cuda/kernels/8bit/prod/`), each named
`<kernel>_8bit_baseline.cuh`: `qkv`, `attention_output`, `mlp_up`, `mlp_down` and `head`, each with its `_input_grad`
and `_weight_grad`. They are the baselines: main's hand-tuned settings, which the tuner's pick has to beat. They keep
main's style, with each knob's default a `#define` at the top of the file. The only code added to each is its entry,
at the top of the file: what the tuner calls.

```cpp
//===----------------------------------------------------------------------===//
// The entry: what a program that tunes this kernel calls
//===----------------------------------------------------------------------===//
struct AttentionOutput8bitEntry {          // everything the entry function runs on
    Tensor output_tensor;                  // {rows, out_features} bfloat16: written
    Tensor bias_tensor;                    // {out_features} bfloat16
    AttentionOutput8bitCopies copies_val;  // the input and the weight, rounded to 8 bits once
    int block_rows_per_group_val = 1;      // launched knob
    int blocks_val = 0;                    // launched knob
    AttentionOutput8bitEntry(size_t rows_val, size_t out_features_val, size_t in_features_val);
    AttentionOutput8bitEntry make_view(size_t rows_val, size_t out_features_val, size_t in_features_val) const;
    bool set_launched_knob(const std::string& knob_name, int knob_value);
};
template <int ROW_GROUPS, int COLUMNS, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PROMOTION_STEPS>
void attention_output_8bit_entry(const AttentionOutput8bitEntry& entry_val);
```

The entry function does what nanochat's model's own call does, with every knob passed in: here it calls
`attention_output_8bit_rounded_at`, the product on inputs already in 8 bits, as the model's are. Which kernel the
tuner runs is data, in `kernels_build_config.json`:

```json
"attention_output_8bit_baseline": {
  "file":     "target/attention_output_8bit_baseline.cuh",
  "function": "attention_output_8bit_entry",
  "entry":    "AttentionOutput8bitEntry",
  "knobs": { ... }
}
```

Only `attention_output_8bit_baseline.cuh` has its entry so far, so only it can be built; the other 14 get theirs
next.

Each kernel multiplies its two sides in FP8 E4M3, each side with one float scale, on the tensor cores (WGMMA), with
tiles loaded by TMA into shared memory, and adds the sums in float registers. A producer warpgroup only loads tiles;
one or two consumer warpgroups only multiply.

`kernels_build_config.json` lists 15 kernels, one for each layer of the model the kernels train and each direction:

| Kernel | m | n | k | Trained now |
| --- | --- | --- | --- | --- |
| `qkv` | 16,384 | 1,536 – 15,360 | 512 – 5,120 | yes (run above) |
| `attention_output` | 16,384 | 512 – 5,120 | 512 – 5,120 | ready |
| `mlp_up` | 16,384 | 2,048 – 20,480 | 512 – 5,120 | ready |
| `mlp_down` | 16,384 | 512 – 5,120 | 2,048 – 20,480 | ready |
| `qkv_input_grad` | 16,384 | 512 – 5,120 | 1,536 – 15,360 | ready |
| `attention_output_input_grad` | 16,384 | 512 – 5,120 | 512 – 5,120 | ready |
| `mlp_up_input_grad` | 16,384 | 512 – 5,120 | 2,048 – 20,480 | ready |
| `mlp_down_input_grad` | 16,384 | 2,048 – 20,480 | 512 – 5,120 | ready |
| `head`, `head_input_grad` | 16,384 | 512 – 5,120 | 512 – 5,120 | not yet |
| `qkv_weight_grad` and the other four `_weight_grad` kernels | the layer's sizes | | 16,384 | not yet |

m is the number of rows of a batch (16,384 tokens). n and k come from the model's width (512 to 5,120) and its MLP
(4 × the width). The kernels marked "not yet" keep a single value for each knob and are not built.

### Knobs

A knob is either **compiled** or **launched**, as `kernels_build_config.json` marks it:

- A **compiled** knob is a template parameter of the kernel. Every combination of compiled values needs its own build,
  so the builder compiles the kernel once for each.
- A **launched** knob is an argument of the kernel's launch, read from the data set's rows at run time. m, n and k are
  launched knobs too.

The knobs of `qkv` and the values `data_set_config.json` gives them:

| Knob | Type | Values | What it sets |
| --- | --- | --- | --- |
| `m` | launched | 16384 | Rows of the left matrix and the output. |
| `n` | launched | 10 sizes, 1,536 – 15,360 | Columns of the output. |
| `k` | launched | 10 sizes, 512 – 5,120 | Length of each sum. |
| `block_rows_per_group` | launched | 16, 32, 64, 128, 256 | The order the blocks walk the output tiles in: how many rows of tiles a group runs down before it moves to the next columns, which sets how much of the inputs stays in L2. |
| `blocks` | launched | 64, 128, 256, 512, 1024, 2048, 4096 | How many blocks are launched; each walks several output tiles. `0` means as many as the GPU runs at once. |
| `row_groups` | compiled | 1, 2 | Consumer warpgroups in a block, each multiplying its own rows of the output tile. |
| `columns` | compiled | 64, 128 | Columns of the output tile, which is also WGMMA's N. |
| `stages` | compiled | 1, 2, 3, 4 | Sets of tiles in shared memory, so loads run ahead of the products. |
| `cluster` | compiled | 1, 2 | Blocks in a cluster, which load shared tiles once for all of them through TMA multicast. |
| `producer_registers` | compiled | 24, 48, 96, 168 | Registers a thread the producer warpgroup keeps (`setmaxnreg`); the consumers take the rest. |
| `in_flight` | compiled | 0, 1, 2, 3 | Steps of WGMMAs left running while the threads go on to the next step (at most `stages` − 1). |
| `promotion_steps` | compiled | 0, 1, 2, 4, 8 | Steps the tensor cores add up in their own accumulator before the sum moves into float registers; 0 means never. More steps run faster and add less accurately. |

The compiled knobs give 2 × 2 × 4 × 2 × 4 × 4 × 5 = 2,560 builds. With the launched knobs, `qkv` has
2,560 × 5 × 7 × 10 × 10 = 8,960,000 settings in all.

`blocks` starts at 64: settings on 1 to 32 blocks run hundreds of times slower than the rest, are never the fastest,
and took most of the timing in an early run. For the same reason `block_rows_per_group` starts at 16.

### The data set

`write_data_set` writes `data/<kernel>.csv`: `data_set_settings`, 3,000, of the kernel's settings, each a different
combination of one value of every knob. Each knob's value is picked at random by its probability: a Gaussian over the
values' places in the knob's list, centered on the list's middle, with the places' own spread, so the middle values
come up more often than the ends. Each run starts from a new random seed, so each data set is a new pick. For
`attention_output_8bit_baseline` that is 3,000 of its 8,960,000 settings, and the knobs' values have these chances:

```text
n                      0.04 0.07 0.10 0.13 0.15 0.15 0.13 0.10 0.07 0.04
block_rows_per_group   0.11 0.24 0.30 0.24 0.11
stages                 0.16 0.34 0.34 0.16
row_groups             0.50 0.50
m                      1.00
```

A header row names the knobs, and each row is one setting:

```text
m,n,k,block_rows_per_group,blocks,row_groups,columns,stages,cluster,producer_registers,in_flight,promotion_steps
16384,4224,1792,16,512,1,128,1,2,168,2,2
16384,3072,5120,128,256,1,128,3,2,48,3,2
```

The rows are in random order, so any run of rows is a fair sample of every knob and every shape. The training program
reads them in order, from the top, and each row is used once. When the rows run out, the training stops and saves
the model: 3,000 settings fill about 11 steps of 256.

Each size knob lists 10 sizes, spread evenly in log2 between its smallest and its largest, all multiples of 64, so
`qkv` has 100 shapes. [Diagram 2](docs/2_write_data_set_activity_diagram.svg) draws how the settings are picked.

### Building the copies the data set uses

`build_kernel` first prints the machine it builds on, since that decides how long the build takes: the CPU, its
physical cores and its threads (as many copies build at once as it has threads), its memory, the free space on its
disk, and nvcc's release, or `not found`, in which case every copy fails:

```text
build machine
  cpu:    13th Gen Intel(R) Core(TM) i7-13620H
  cores:  8 physical, 16 threads
  memory: 8.2 GB, 7.6 GB free
  disk:   215.9 GB free
  nvcc:   release 12.5, V12.5.82
```

Then it works out which copies to build, as `build_mode` in `tuner/config.h` says:

- `all`, the default: one copy for every combination of the compiled knobs' values, 2,560 for
  `attention_output_8bit_baseline`. The program then runs any data set, so a new data set needs no new build.
- `data_set`: only the copies the data set's settings use. It reads the data set and groups its settings by their
  compiled knobs' values. Settings with the same compiled values run on the same copy, whatever their launched knobs,
  so each group is one copy to build. The data set is written first, and a new data set needs a new build.
  `attention_output_8bit_baseline`'s 3,000 settings form about 1,480 groups, most picks between 1,440 and 1,530, so a
  little over half of its 2,560 copies are built, in a little over half the time.

Then it:

1. writes the kernel's copy file, `build/<kernel>/kernel_copy.cu`, which lists the kernel's compiled knobs' macros in
   `kernels_build_config.json`'s order:

   ```cpp
   const bool is_added = add_kernel_copy<KNOB_ROW_GROUPS, KNOB_COLUMNS, KNOB_STAGES, KNOB_CLUSTER,
                                         KNOB_PRODUCER_REGISTERS, KNOB_IN_FLIGHT, KNOB_PROMOTION_STEPS>();
   ```

2. writes the kernel's flags into `build/<kernel>/kernel_flags.txt`, from `kernels_build_config.json`:

   ```text
   -DKERNEL_FUNCTION=attention_output_8bit_entry -DKERNEL_ENTRY=AttentionOutput8bitEntry
   -include target/attention_output_8bit_baseline.cuh -include tuner/kernel_runs/attention_output_8bit_baseline_run.cuh
   ```

3. runs one nvcc for each combination of compiled values it builds, as many at once as the CPU has cores. Each reads the
   kernel's flags (`--options-file build/attention_output_8bit_baseline/kernel_flags.txt`), passes each compiled knob as a macro
   (`-DKNOB_ROW_GROUPS=2`), and compiles the copy file into its own object file (`-c`), with nvcc's output in a log
   beside it. The log holds ptxas's report too (`-Xptxas -v`): each kernel function's registers, spills, stack, static
   shared memory and constant memory, which go into each setting's row. Each object file adds its copy of the kernel to a table the timing program looks settings up in. As
   each copy ends, it prints a line: the copy, whether it built, how long nvcc took, and how long the whole build has
   run and has left:

   ```text
   building all 2560 copies of attention_output_8bit_baseline, 2 at once
   [  12/2560] 1_64_1_1_24_2_4            built  in   41.3 s | 0:04:12 so far, about 14:51:48 left
   [  13/2560] 1_64_1_1_24_2_8            failed in    3.2 s | 0:04:15 so far, about 13:52:40 left
   ```

   With `build_mode` `data_set`, the first line says how many of the copies the data set uses instead:
   `the data set uses 1484 of the 2560 copies of attention_output_8bit_baseline: building them, 2 at once`.

   At the end it prints how many copies built and how long a copy took on average, then how long the link took.
4. lists the object files that built in `objects.txt` and links them with `time_kernel_settings.cu`, with the same
   kernel's flags and NVML, into the timing program, `build/<kernel>/<kernel>`.

A combination that fails to build is reported and left out of the link. Its log says why.
[Diagram 3](docs/3_build_kernel_activity_diagram.svg) draws the build. The training program, `train_cost_model.cu`,
names no kernel and is built on its own by `make train`.

If only `time_kernel_settings.cu` changes, `make relink` links it again without building the copies, which runs:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a \
  --options-file build/qkv_8bit_baseline/kernel_flags.txt tools/time_kernel_settings.cu \
  --options-file build/qkv_8bit_baseline/objects.txt -L/usr/local/cuda/lib64/stubs -lnvidia-ml \
  -o build/qkv_8bit_baseline/qkv_8bit_baseline
```

### Timing a setting

The training program never runs the kernel itself. It starts the kernel's timing program, `build/<kernel>/<kernel>`,
as a worker: a process of its own, which it sends each setting to through a pipe, one line at a time, and reads how the
setting's run ended back from through another. A kernel that crashes the GPU, with an illegal instruction for one,
breaks the CUDA context of the process that ran it for good: every CUDA call after it fails, and only a new process can
use the GPU again. With the kernel in a worker, only the worker is lost, and the training goes on.

The worker makes the kernel's inputs once, when it starts, at the largest shape the data set holds (for `qkv`,
16,384 × 5,120 by 15,360 × 5,120). A setting at a smaller shape runs on views of the first values of those tensors,
so a new shape costs nothing. (Making new random inputs for each shape took about a second a setting, and left the GPU
idle.)

The first time a worker uses a copy, it runs it once untimed, since a copy's first launch also loads its code onto the
GPU. A setting then runs:

- in training, **1 timed run** and no warmup: a thirteenth of the runs the validation takes, for a little more noise,
  which the model learns through;
- in the validation batch, which is timed once and measured all through the training, **3 warmup runs**, not counted,
  then **10 timed runs**, whose mean is the setting's time.

Each run is timed on the GPU with CUDA events. If any run takes longer than **20 ms**, the setting is marked
`too_slow`, skipped, and not trained on.

Right after a setting's runs, the worker reads the GPU's state through NVML: its SM and memory clocks, the power it
draws and may draw, its temperature, and the worst reason it holds its clocks back (power, heat, or none). It sends
them back with the setting's time, and they go into the setting's row as fields the model learns to predict.

A setting that fails is trained on, so the model learns to rank such settings last: its row holds how it failed, 0
TFLOP/s and no milliseconds. It fails in one of four ways:

- `compile_failed`: its copy did not build, so it is not run;
- `launch_failed`: the launch fails, and the worker goes on;
- `crashed`: the kernel crashes the GPU. The worker answers `crashed` and exits, or dies before it answers, and the
  training program starts a new one;
- a hang: the worker gives no answer within **10 s**. The training program ends it, counts the setting as `crashed`
  and starts a new one.

A crash is taken to come from the copy, what it was built with, so the training program remembers each copy that
crashed, prints a `crashed` line for it, and counts the copy's later settings as `crashed` without running them: each
copy costs at most one new worker. Each step keeps timing the data set's next rows until 256 settings are timed.
[Diagram 4.1](docs/4_1_time_kernel_setting_activity_diagram.svg) draws these steps, and how a built copy is found for a
setting's compiled knobs.

### Profiling a setting

Once a batch is timed, every setting in it that ran is profiled with Nsight Compute. A second worker starts: the same
timing program, run under `ncu`, which runs each setting once more and measures how it used the GPU. ncu profiles only
the kernels run between `cudaProfilerStart` and `cudaProfilerStop`, and the timing program runs an empty marker kernel,
`mark_setting_kernel`, before each setting's runs there, so the CSV ncu writes, `build/<kernel>/profile.csv`, tells one
setting's kernels from the next. A setting's numbers are those of its longest kernel, the one that does the work.

`configs/profile_config.json` names the metric each number is read from: the DRAM's bytes and bandwidth, the L2's hit
rate, the shared memory's throughput and bank conflicts, the tensor cores' use, the occupancy, the warps' stalls, the
instructions, and the launch: its blocks, its waves and its dynamic shared memory. From the limit each resource
(registers, shared memory, threads, blocks) puts on the blocks an SM runs at once, the row gets the smallest, the
resource that sets it, and how full the last wave is.

ncu writes its CSV as it ends, so each batch's settings are profiled in one session that ends with them. A setting
that crashes the profile worker leaves the settings of its session without a profile, and a new worker profiles the
rest. Profiling takes far longer than timing: ncu replays each kernel once for each group of metrics it can read
together.

The GPU's SM clock is left free, as it is when the kernels run in training. The clock moves a little with power and
heat (1,725 – 1,755 MHz in the first run, at 265 – 305 W), and a setting's time moves with it; this noise is accepted
rather than locking the clock to a speed the kernels never run at.

### Scores and the FP8 peak

A setting's speed is its TFLOP/s, 2 × m × n × k / time. The model's **score** at a hidden number's token is its
prediction of that number, and the score at the TFLOP/s token ranks the settings. The validation compares a setting's
TFLOP/s with the peak:

```text
peak  = SMs × 8,192 FP8 operations per SM per clock × the GPU's top SM clock
```

8,192 is 4 tensor cores × 1,024 FP8 multiply-adds × 2 operations, without sparsity. The SM count and the top clock
are read from the GPU, so the peak is right for any H100: on an H100 PCIe, 114 × 8,192 × 1,755 MHz = 1,639 TFLOP/s.

The TFLOP/s goes in as every number does, (log2(1 + TFLOP/s) − mean) / spread, so the loss treats a 10 % error about
the same on a fast setting and on a slow one, and a failed setting, at 0 TFLOP/s, lands below every setting that ran.

### The cost model

The model reads a setting as a row of tokens and predicts the fields its run would show.

**Tokens.** A row is one token for the kernel, one for each knob, then one for each field `dictionary.json` names:

| Part | Fields | Known |
| --- | --- | --- |
| Input categories | `occupancy_limit`, `roofline_bound` | before the run: the model reads them |
| Input numbers | the copy's compile numbers from ptxas; the launch's blocks, waves and occupancy; the product's operations, fewest bytes and their ratio, and the shared memory a block takes; the GPU's SMs, L2, top clock, FP8 peak, bandwidth, driver and CUDA versions | before the run |
| Hidden categories | `status`, `throttle_reason` | only after the run: the model predicts them |
| Hidden numbers | `milliseconds`, `tflops`, the GPU's state, the profile's 20 numbers | only after the run |

The launch's numbers are known before a run in principle, from the kernel's resources, but are read from the profile.
An input with no value, from a setting whose copy did not build or that was not profiled, goes in as its category's
hidden token or as 0. A `qkv` setting is 1 + 12 knobs + 56 fields = **69 tokens**.

Each knob's value is one token. `dictionary.json` gives each value of each knob its own token id
(`stages` 3 and `cluster` 2 are different tokens), so the model learns what each value does. The sizes m, n and k are
different: each has one token id whatever its size, and the size goes in as a number,

```text
normalized size = (log2(size) − 12) / 2
token row       = embedding_table[size knob's id] + normalized size × value_weight[size knob's id]
```

so a size the model never saw still lands between the sizes beside it. A number field goes in the same way, as
(log2(1 + number) − mean) / spread, its mean and spread over the first training batch. A hidden field goes in as its
token id alone, whatever its value: the model's output at that token is its prediction.

**Blocks.** The tokens go through 3 transformer blocks. Each block is a layer norm, **bidirectional** attention (a
setting's tokens are a set, with no order, so every token sees every other one and there are no positions), a
residual add, a layer norm, an MLP (128 → 512 → GELU → 128) and a residual add. Every product runs in 8 bits on the
tensor cores, and attention's query, key and value are rounded to E4M3 too.

**Heads.** After the last block, every token's row goes through a final layer norm, a linear layer and GELU
(128 → 128), the readout. Two heads read it: the **score head**, a weighted sum with a bias, gives each token a number,
the prediction at a hidden number; the **category head**, a linear layer, gives each token a logit for each of the
hidden categories' 13 values, the prediction at a hidden category.

| Part | Tensors | Parameters |
| --- | --- | ---: |
| Token embedding | `embedding_table` {145, 128}, `value_weight` {145, 128} | 37,120 |
| Each of 3 blocks | layer norms {128} × 4, `qkv` {384, 128} + bias, attention output {128, 128} + bias, MLP up {512, 128} + bias, MLP down {128, 512} + bias | 198,272 each |
| Heads | final layer norm {128} × 2, readout {128, 128} + bias, score weight {128}, score bias {4}, category weight {13, 128}, category bias {16} | 18,580 |
| **Total** | 46 tensors | **650,516** |

vocab_size, 145, is the largest token id in `dictionary.json` + 1. The biases of the two heads are padded to a
multiple of 4, of which only the first values are used, because AdamW steps a tensor 4 values at a time.

### Training

There is no fixed training set: each step times the data set's next settings until 256 are timed, trains one step on
those 256, and moves on, so every timed setting is used for exactly one step.
[Diagram 4](docs/4_train_cost_model_activity_diagram.svg) draws the training loop.

The number of steps follows **Chinchilla's rule** (Hoffmann et al., 2022), about 20 training tokens for each of the
model's parameters:

```text
steps = parameters × 20 / (tokens a setting × settings a step)
      = 650,516 × 20 / (69 × 256) = 736 steps, 188,416 settings
```

| Setting | Value |
| --- | --- |
| Loss | One number: each hidden number's squared error and each hidden category's cross entropy, each field's mean over the settings that know it, weighted 1.0 for `tflops` and 0.5 shared by the other 28 hidden fields |
| Optimizer | AdamW, its first and second moments in FP8 E4M3 (one float scale per warp), float master weights |
| Peak learning rate | 1e-3 |
| Schedule | Linear warmup over 200 steps, then half a cosine down to 0 at the last step |
| β1, β2, ε | 0.9, 0.95, 1e-8 |
| Weight decay | 0.01 |
| Gradient clipping | Global norm 1.0 |
| Batch | 256 settings |
| Initialization | Normal, standard deviation 0.02, seed 2 |

AdamW's step counter starts at 1, as its bias correction needs.

### Validation

Before the training starts, the program picks a **validation shape** the model never trains on: each of m, n and k is
picked at random (seed 5) as a multiple of 64 between its list's smallest and largest value, but not in the list. A
size with one listed value (m for `qkv`) keeps it. It times and profiles 256 settings at that shape, from the data
set's own rows with the shape changed, once.

Every 100 steps and at the end, it runs the model on that batch, without training on it, and reports:

- the **validation loss**, the model's loss there, every hidden field's together;
- **pick**: how close to the peak the setting with the highest predicted TFLOP/s really runs. This is the setting the
  tuner would choose;
- **best**: how close to the peak the batch's fastest setting runs. This is the most any choice could get;
- **median**: how close to the peak the batch's median setting runs: a choice at random.

The closer pick comes to best, the better the model chooses settings at sizes it has not seen.

### Saving the model

The model is saved every 500 steps and once more at the end, to a folder kept the way Hugging Face keeps a model, as
the main branch's `export_safetensors.py` writes nanochat's:

```text
models/qkv_8bit_baseline/
├── model.safetensors   every parameter, by name, in bfloat16
├── config.json         the kernel, the knobs in token order, the model's sizes, how sizes and numbers are normalized,
│                       a row's tokens, the speed field, the step
└── dictionary.json     the tokenizer: a copy of configs/dictionary.json
```

Each file is written as `<name>.unfinished` first and renamed when it is whole, so a run stopped during a save leaves
the last whole file in place.

`model.safetensors` is in the [safetensors](https://github.com/huggingface/safetensors) format: an 8-byte little-endian
header length, a JSON header naming each tensor's dtype, shape and byte range, then the raw bytes. It holds no Python
pickle, so loading it runs no code. The tensors, with `embedding_dim` 128 and `<b>` each block from 0:

| Name | Shape |
| --- | --- |
| `embedding_table`, `value_weight` | {vocab_size, 128} |
| `blocks.<b>.ln1.weight`, `.bias` | {128} |
| `blocks.<b>.qkv.weight`, `.bias` | {384, 128}, {384} |
| `blocks.<b>.attention_out.weight`, `.bias` | {128, 128}, {128} |
| `blocks.<b>.ln2.weight`, `.bias` | {128} |
| `blocks.<b>.mlp_up.weight`, `.bias` | {512, 128}, {512} |
| `blocks.<b>.mlp_down.weight`, `.bias` | {128, 512}, {128} |
| `lnf.weight`, `.bias` | {128} |
| `readout.weight`, `.bias` | {128, 128}, {128} |
| `score.weight`, `.bias` | {128}, {4}: only the first bias value is used |
| `category.weight`, `.bias` | {13, 128}, {16}: only the first 13 bias values are used |

A weight is `{out, in}`, as `torch.nn.Linear` keeps it. For `qkv` that is 46 tensors, 650,516 parameters.

`config.json` for `qkv`:

```json
{
  "kernel": "qkv_8bit_baseline",
  "step": 500,
  "knob_names": ["m", "n", "k", "block_rows_per_group", "blocks", "row_groups", "columns", "stages", "cluster",
                 "producer_registers", "in_flight", "promotion_steps"],
  "vocab_size": 145,
  "embedding_dim": 128,
  "block_count": 3,
  "head_size": 128,
  "layer_norm_epsilon": 1e-05,
  "size_log2_mean": 12.0,
  "size_log2_spread": 2.0,
  "row_tokens": 69,
  "speed_field": "tflops",
  "peak_fp8_tflops": 1639.0,
  "number_statistics": {
    "tflops": {"mean": 8.6, "spread": 1.2},
    ...
  }
}
```

Loading it in Python:

```python
import json
from safetensors.torch import load_file

tensors = load_file("models/qkv_8bit_baseline/model.safetensors")   # {name: torch.Tensor}, bfloat16
config = json.load(open("models/qkv_8bit_baseline/config.json"))
dictionary = json.load(open("models/qkv_8bit_baseline/dictionary.json"))
print(tensors["blocks.0.qkv.weight"].shape)           # torch.Size([384, 128])
```

## Using a trained model

> `python/cost_model.py` still reads the model as it was before the rows held fields: a summary token and one score a
> setting. It cannot load a model trained now until it is brought up to date.

`python/cost_model.py` loads a saved model folder into PyTorch and uses it without a build or a kernel: it predicts
how fast settings run, and picks the fastest setting for a shape out of every combination
`configs/data_set_config.json` lists. It needs no GPU. The training runs on this project's own CUDA kernels because
its speed matters; using a trained model does not, so the file builds the same model from PyTorch's own layers
(`nn.Embedding`, `nn.TransformerEncoder` with pre-norm blocks and no mask, `nn.LayerNorm`, `nn.Linear`) and loads the
saved weights into them. [Diagram 5](docs/5_cost_model_activity_diagram.svg) draws its command-line run.

```sh
pip install -r python/requirements.txt
python python/cost_model.py --model models/qkv_8bit_baseline --shape 16384 4736 832 --top 5
```

```text
qkv at m 16384 n 4736 k 832: 89600 settings scored, model of step 500
  1.  36.6% of peak,  599.5 TFLOP/s | block_rows_per_group 16 blocks 2048 row_groups 2 columns 128 stages 4 cluster 1 producer_registers 24 in_flight 0 promotion_steps 0
  2.  36.5% of peak,  598.8 TFLOP/s | block_rows_per_group 16 blocks 1024 row_groups 2 columns 128 stages 4 cluster 1 producer_registers 24 in_flight 0 promotion_steps 0
  ...
```

It scores all 89,600 settings of a `qkv` shape in about 10 seconds on a CPU. From Python:

```python
import sys; sys.path.insert(0, "python")
from cost_model import CostModel

cost_model = CostModel.load("models/qkv_8bit_baseline")                  # device="cuda" to run it on a GPU
best = cost_model.find_best_settings(m=16384, n=4736, k=832, top=3)
for setting, percent in best:
    print(f"{percent:.1f}% of peak", setting)

setting = {"m": 16384, "n": 4736, "k": 832, "block_rows_per_group": 16, "blocks": 2048, "row_groups": 2,
           "columns": 128, "stages": 4, "cluster": 1, "producer_registers": 24, "in_flight": 0, "promotion_steps": 0}
print(cost_model.predict_peak_percents([setting]))          # its share of the FP8 peak, in percent
print(cost_model.predict_tflops([setting]))                 # its TFLOP/s, at the peak it was trained against
```

| Method | Gives |
| --- | --- |
| `CostModel.load(folder, device="cpu")` | The trained model from a saved folder, its weights in float32: an `nn.Module`. |
| `predict_scores(settings)` | Each setting's predicted score, ln(TFLOP/s / peak). |
| `predict_peak_percents(settings)` | Each setting's predicted share of the FP8 peak, in percent. |
| `predict_tflops(settings)` | Each setting's predicted TFLOP/s. |
| `list_settings_at_shape(m, n, k)` | Every combination of the other knobs' values at that shape. |
| `find_best_settings(m, n, k, top)` | The `top` settings predicted fastest at that shape, with their percent of peak. |
| `tokenize(settings)`, `cost_model(token_ids, token_values)` | The model's own steps, for batches of tokens. |

A setting is a dict with a value for every knob in `config.json`'s `knob_names`. The file runs the products in
float32 where the GPU runs them in 8 bits, so its scores differ from the training's by about the rounding, which is
small next to the model's own error. The model has not seen which compiled settings failed to build, so check a
pick is in `build/<kernel>/objects.txt` before using it.

## Reading the log

The training program first prints its setup:

```text
kernel   qkv_8bit_baseline | data set data/qkv_8bit_baseline.csv | 12 knobs
model    3 blocks | embedding_dim 128 | vocab_size 145 | 650516 parameters
row      69 tokens: the kernel, 12 knobs, 56 fields | loss weight 1.00 on tflops, 0.50 shared by the other hidden fields
training 736 steps x 256 settings = 188416 settings | 20 tokens a parameter | 69 tokens a setting
lr       peak 1.00e-03 | min 0.00e+00 | 200 warmup steps, then a cosine to step 736
adamw    beta1 0.900 | beta2 0.950 | eps 1e-08 | weight decay 0.010 | gradient norm clipped at 1.00
timing   training 0 warmup + 1 timed runs a setting | validation 3 warmup + 10 timed runs | a failed setting trained at 0 TFLOP/s | a step's loss printed every 10 steps
profile  every setting that ran, once more under Nsight Compute | 0 warmup + 1 timed run | its longest kernel measured
gpu      114 SMs | L2 50 MB | SM clock free, top 1755 MHz | FP8 peak 1639.0 TFLOP/s at the top clock | memory 2039 GB/s
init     model seed 2 | validation seed 5 | init std 0.020 | sizes as (log2 - 12.0) / 2.0 | numbers as (log2(1 + x) - mean) / spread, over the first batch
```

Then three kinds of lines:

```text
step    500 | loss 0.0084 | norm 0.1665 | lr 9.83e-04 | 3.03 ms | 84427 settings/s
val      step    500 | val loss 0.0259 | peak: pick 28.9% best 28.9% median 13.9% | shape m 16384 n 4736 k 832
saved    models/qkv_8bit_baseline after step 500
```

| Line | Printed | Field | Meaning |
| --- | --- | --- | --- |
| `step` | every 10 steps | `loss` | The batch's loss before the step. |
| | | `norm` | The norm of all the gradients together, before clipping. Above 1.0 it was clipped. |
| | | `lr` | The learning rate the step used. |
| | | `ms`, `settings/s` | How long the model's own step took, and the settings a second that makes. Timing the batch's settings, most of each step, is not counted. |
| `val` | every 100 steps and at the end | `val loss` | The loss on the validation batch. |
| | | `pick`, `best`, `median` | The percent of the FP8 peak reached by the model's pick, the batch's fastest and its median setting (see [Validation](#validation)). |
| | | `shape` | The validation shape. |
| `saved` | every 500 steps and at the end | | The model was saved to this file. |

When a copy crashes the GPU, a `crashed` line names the copy, by its compiled knobs' values, and the setting that
crashed it. A `profile` line says a profile session's settings keep no profile, because one of them crashed the
profile worker or ncu's CSV held another number of settings than were sent. The workers' own messages, such as their
errors, come out in the same log.

What a healthy run looked like with the old model: the loss fell from about 3 to below 0.1 within the first 60 steps,
as the model learned the scores' overall level; the norm, often above 1 at first, settled below 1; and pick reached
best and stayed there. The new model's loss sums every hidden field, so its numbers are not comparable.

## Configuration

Every setting lives in `tuner/config.h` or in one of the four JSON files in `configs/`:

| File | Holds |
| --- | --- |
| `tuner/config.h` | Every constant the programs use: paths, the kernel to build, nvcc's flags, the data set's size, the model's size, the training's settings, the timing. |
| `kernels_build_config.json` | Each kernel's file, entry and knobs, whether each knob is `compiled` or `launched`, and the bytes of each value it reads and writes (`input_value_bytes`, `output_value_bytes`). |
| `data_set_config.json` | Each knob's values, for each kernel. The data set is picked from them by probability, and the builder builds every compiled combination, or only those the data set's settings use. |
| `dictionary.json` | The token id of each kernel, each knob value, each size knob, and each field of a row: its categories' values and its numbers, inputs and hidden. |
| `profile_config.json` | The ncu metric each profiled number is read from, the metric of each resource's limit on the blocks an SM runs at once, and the metric of a kernel's time. |

The constants of `config.h` most often changed:

| Constant | Value | What it sets |
| --- | --- | --- |
| `built_kernel_name` | `"qkv_8bit_baseline"` | The kernel `write_data_set` and `build_kernel` work on. |
| `build_mode` | `BuildMode::all` | Which copies `build_kernel` builds: `all`, every combination of the compiled knobs; `data_set`, one for each group of the data set's settings with the same compiled knobs. |
| `data_set_settings` | 3,000 | Settings in the data set. |
| `embedding_dim` | 128 | Numbers in each token's row; a whole number of 128-wide attention heads. |
| `block_count` | 3 | Transformer blocks. |
| `batch_settings` | 256 | Settings a training step; a multiple of 16. |
| `tokens_per_parameter` | 20 | Chinchilla's rule, which sets the number of steps. |
| `adamw_learning_rate` | 1e-3 | The peak learning rate. |
| `warmup_steps` | 200 | Steps of linear warmup. |
| `min_learning_rate` | 0 | The learning rate at the last step. |
| `train_warmup_run_count`, `train_timed_run_count` | 0, 1 | Runs of each training setting. |
| `validation_warmup_run_count`, `validation_timed_run_count` | 3, 10 | Runs of each validation setting. |
| `max_run_milliseconds` | 20 | A setting with a run slower than this is skipped. |
| `worker_start_seconds`, `worker_reply_seconds` | 120, 10 | How long the training program waits for a new worker to be ready, and for its answer about a setting. |
| `profile_reply_seconds` | 120 | How long it waits for the profile worker's answer about a setting. |
| `speed_loss_weight`, `other_fields_loss_weight` | 1.0, 0.5 | The loss's weight on the TFLOP/s, and the weight the other hidden fields share. |
| `validation_every` | 100 | Steps between validation measures. |
| `save_model_every` | 500 | Steps between saves. |
| `print_loss_every` | 10 | Steps between `step` lines. |
| `validation_seed`, `cost_model_seed` | 5, 2 | The validation shape and the model's first parameters. |

Changing a knob's values in `data_set_config.json` needs a new data set, and a new build if the knob is compiled. A
new value also needs a token id in `dictionary.json`, and vocab_size follows from that file.

## Repository layout

The folders follow the roles the [Pitchfork layout](https://mizux.github.io/pitchfork) and
[CUTLASS](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/code_organization.html) use: code by what it is for,
the programs in `tools/`, checks in `tests/`, code not written here in `third_party/`, and everything the programs
write at the root, outside the code, where git ignores it.

```text
ATFormer/
├── kernels/                       the cost model's layers, which its training runs, in 8 bits where they multiply
│   ├── token_embedding.cuh        tokens from token ids and sizes
│   ├── bidirectional_attention_8bit.cuh
│   ├── layer_norm.cuh, gelu_8bit.cuh, residual.cuh
│   ├── score_head.cuh, category_head.cuh, mse_loss.cuh, cross_entropy_loss.cuh
│   └── adamw_8bit.cuh, grad_norm.cuh, attention_8bit.cuh, linear_8bit.cuh, gelu.cuh
├── target/                        the language model's kernels, the ones the tuner tunes
│   └── <kernel>_8bit_baseline.cuh nanochat's 15 hand-tuned kernels, from its main branch
├── common/                        code both folders' kernels share
│   ├── round_8bit.cuh             rounds bfloat16 to FP8 E4M3 with its scales
│   ├── tensor.cuh                 a GPU tensor: shape, dtype, views, copies to and from the CPU
│   ├── tensor_buffer.cuh
│   └── cuda_common.h              CUDA error checks and the H100's numbers
├── structures/                    the structures the kernels use, one file each
├── tuner/                         the tuner's headers
│   ├── config.h                   every constant the programs use
│   ├── data_set.h                 picks and writes the data set's settings
│   ├── timing.cuh                 times one launch, and a setting as the mean of its runs
│   ├── timing_worker.h            starts a worker, and sends it settings and reads their times back
│   ├── gpu_state.h                reads the GPU's clocks, power, temperature and throttle reason through NVML
│   ├── machine_numbers.h          reads the GPU's SMs, L2, top clock, FP8 peak and bandwidth
│   ├── cuda_error.h               turns a failed CUDA call into the tuner's error
│   ├── compile_log.h              reads ptxas's report from a copy's log
│   ├── kernel_profile.h           the ncu command, and reading its CSV back by setting
│   ├── kernel_setting_row.h       fills a setting's row: its run, its copy, its shape, the GPU, its profile
│   ├── kernel_runs/               one run file for each kernel (attention_output_8bit_baseline_run.cuh)
│   └── structures/                the tuner's structures, one file each; Error.h and Enums.h at the top
│       ├── build/                 what the builder reads and makes (Knob, KernelBuildConfig, KernelObjectFile,
│       │                          KernelCopyBuildResult, BuildMachine)
│       ├── run/                   a setting, its inputs, how its run ended, its row, the workers (KernelSetting,
│       │                          *KernelInput, TimingRequest, TimingWorker, KernelSettingRow, ProfileConfig)
│       ├── cost_model/            the model and its tokens (CostModelParameters, ...Activations, Tokenizer,
│       │                          RowToken, NumberStatistic)
│       └── train/                 what training keeps and reports (CostModelTrainState, TrainBatch, results)
├── tools/                         the programs, one file each
│   ├── write_data_set.cpp         writes a kernel's data set
│   ├── build_kernel.cpp           builds a kernel's copies and links its timing program
│   ├── time_kernel_settings.cu    the timing program: times the settings it is sent, as the training's worker
│   └── train_cost_model.cu        times and profiles settings through the workers, trains, validates and saves
│                                  the cost model
├── python/
│   ├── cost_model.py              loads a saved model and picks settings, in plain PyTorch
│   └── requirements.txt
├── tests/
│   └── test_dictionary.cpp        checks dictionary.json against the configs and profile_config.json
├── configs/                       kernels_build_config.json, data_set_config.json, dictionary.json,
│                                  profile_config.json
├── third_party/
│   └── json.hpp                   nlohmann/json
├── docs/                          a UML activity diagram of each main flow, in PlantUML, each with its rendered .svg;
│   │                              each file's number is its reading order: 0 first, then the step it draws
│   ├── 0_pipeline_activity_diagram.puml                the whole tuner, from make test to a trained model
│   ├── 1_test_dictionary_activity_diagram.puml         step 1, make test
│   ├── 2_write_data_set_activity_diagram.puml          step 2, make data
│   ├── 3_build_kernel_activity_diagram.puml            step 3, make build
│   ├── 4_train_cost_model_activity_diagram.puml        step 4, make train
│   ├── 4_1_time_kernel_setting_activity_diagram.puml   inside step 4: timing one setting
│   └── 5_cost_model_activity_diagram.puml              step 5, python/cost_model.py
├── Makefile                       test, data, build, relink, train, clean
├── data/                          written: <kernel>.csv
├── models/                        written: <kernel>/ with model.safetensors, config.json, dictionary.json
├── build/                         written: the programs, and <kernel>/ with its object files, logs, timing program
│                                  and profile.csv
└── logs/                          written: the training logs
```

## Adding a kernel

1. **The kernel.** Put it in `target/`, and add its entry at the top of the file: the entry structure (made at a
   size, with `make_view` for a smaller one) and the entry function, which takes each compiled knob as a template
   parameter and each launched knob as an argument and does what the model's call does. See
   `attention_output_8bit_baseline.cuh`.
2. **Its run file.** Copy `tuner/kernel_runs/attention_output_8bit_baseline_run.cuh` to
   `tuner/kernel_runs/<kernel>_run.cuh`: the builder finds it by the kernel's name. Change only its first part,
   "particular to this kernel": what its input holds, how its entry is made (`init_kernel_input`), which knobs are
   its sizes (`set_kernel_size`) and how its entry is viewed at a setting's sizes (`make_kernel_entry_view`). The
   second part, "the same in every run file", stays as it is.
3. **Its configs.** Add the kernel to `configs/kernels_build_config.json` with its `file`, `function`, `entry`, the
   bytes of its values (`input_value_bytes`, `output_value_bytes`) and knobs, their values to
   `configs/data_set_config.json`, and a token id for the kernel and for each new knob value to
   `configs/dictionary.json`. `make test` says which values still have no token id.
4. **Build and run.** Set `built_kernel_name` in `config.h` and follow [Quick start](#quick-start).

## Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `make build` reports every copy failed | `nvcc` is not on the path. Run `export PATH=/usr/local/cuda/bin:$PATH` and build again. A copy's log in `build/<kernel>/` says why it failed. |
| `key '16' not found` (or another value) | A knob value in `data_set_config.json` has no token id in `dictionary.json`. `make test` lists every such value; add a token id for each. |
| `cannot open the file: data/<kernel>.csv` | The data set was not written, or the programs ran from another folder. Run `make data` from the repository's root. |
| Each step takes far longer than 6 s | Too many slow settings: check that `blocks` and `block_rows_per_group` start at 64 and 16, and that `max_run_milliseconds` is set. |
| The loss jumps from check to check | Expected while the learning rate is at its peak; watch the trend across several checks. |
| `make build` reports some copies failed, their logs ending in a `ptxas` crash | CUDA 12.5's `ptxas` crashes on some copies. Build with CUDA 12.8, which builds them all; or train as it is, since a setting whose copy did not build is trained on as `compile_failed`. |
| Every batch prints a `profile` line saying its settings keep no profile | ncu could not read the GPU's counters: run as root, or set the driver's `NVreg_RestrictProfilingToAdminUsers=0`. `build/<kernel>/profile.csv` holds ncu's own message. |
| `error: a command failed: build/<kernel>/<kernel>` | The timing worker could not start, or met an error of its own; its message is printed just above. Run `make build` if the timing program is missing. |
| The run stops before the last step | The data set ran out of rows. Settings that are too slow are skipped: write the data set with a larger `data_set_settings`. With `build_mode` `data_set`, after a new `make data`, run `make build` again, or the new data set's copies are trained on as `compile_failed`. |

## Limitations

- Only `qkv` has been trained, and only for 520 of its 3,853 steps. The other trained kernels are ready but not run.
- The validation batch is one shape. A model can pick the best setting there and still miss at other shapes; more
  validation shapes would give a fairer measure.
- m is fixed at 16,384 for every kernel but the weight gradients, so the model learns only n and k.
- Times are taken with the SM clock free. The noise is small but real, and the peak assumes the top clock, which the
  GPU does not always hold under load.
- The tuner trains the model and reports its picks on the validation batch; it does not yet write out the best
  setting for each shape for the kernels to use.
- The `head` and `_weight_grad` kernels keep one value for each knob and are not tuned.
- Settings over 20 ms are skipped, so the model has never seen them; it may predict them too fast.
- A crash is taken to come from the copy, so when a crash depends on a launched knob or the shape, the copy's other
  settings are trained on as crashed too.
- A training setting is timed with one run, so its time carries the clock's noise in full.
- Every setting that ran is profiled, which takes far longer than timing it.
- The category head's softmax runs over all 13 values of both hidden categories at once, so a token can give some of
  its probability to the other category's values; the model learns to put it on its own.
- `input_value_bytes` and `output_value_bytes` are set by hand from what each kernel reads and writes, and the fewest
  bytes they give leave out the scales the 8-bit kernels read beside their values.
- Of several kernel functions in a copy, ptxas's numbers are taken from the one with the most registers, and ncu's
  from the kernel that ran longest; a copy whose work is split evenly between kernels is described by one of them.
  Each copy's log also reports the small kernels the shared headers hold (rounding, converting, filling): in a copy of
  `attention_output_8bit_baseline` the main kernel uses 168 registers and the largest rounding kernel 160, so a main
  kernel that uses fewer registers than that would be misread.
- CUDA 12.8's ptxas no longer reports a kernel's constant memory, so `constant_memory_bytes` is 0 in every row.

## References

- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla),
  2022: the number of training tokens for a model's size.
- Chen et al., [Learning to Optimize Tensor Programs](https://arxiv.org/abs/1805.08166) (AutoTVM), 2018: a learned
  cost model of a kernel's knobs.
- Shao et al., [Tensor Program Optimization with Probabilistic Programs](https://arxiv.org/abs/2205.13603)
  (MetaSchedule), 2022: the tuner's parts, a search space, a cost model and a measurer.
- Bai et al., ATFormer: A Learned Performance Model with Transfer Learning Across Devices for Deep Learning Tensor
  Programs, EMNLP 2023: a transformer as a kernel's cost model.
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass): Hopper GEMMs with WGMMA, TMA and warp-specialized pipelines.
- Karpathy, [llm.c](https://github.com/karpathy/llm.c): the file layout, a short program over small headers.
- NVIDIA, NVIDIA H100 Tensor Core GPU Architecture (white paper), 2022: the FP8 tensor cores, WGMMA and TMA.

## License

See `LICENSE`.
