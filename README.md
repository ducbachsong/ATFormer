# ATFormer

ATFormer is a set of 8-bit (FP8 E4M3) CUDA kernels for training a transformer on the NVIDIA H100, together with a
learned tuner for them. Every kernel has knobs (its tile sizes, its pipeline stages, its cluster size, how many blocks
it launches), and the fastest setting of those knobs changes with the size of the matrices it multiplies. Instead of
timing every setting at every size, the tuner trains a small transformer that writes a fast setting for any size,
including sizes it was never timed at. It learns in two stages, as a language model is first pretrained on text and
then taught to answer: first it learns to fill in hidden knobs of settings that were timed, then it fills in settings
itself, they are timed, and it learns to fill them in with the faster values (GRPO).

The cost model is itself trained with the same kind of 8-bit kernels it tunes: its products run on the tensor cores in
FP8, and AdamW keeps its moments in 8 bits.

> **Status.** The kernels for the forward and input_grad products are written, and the tuner is complete for them.
> One kernel, `qkv`, has been built and trained so far: see [Results](#results). Each of the others needs its entry
> written, then a build and a run. The model has since changed: it no longer predicts a setting's speed, but writes a
> setting's knobs itself, one at a time, and is trained in two stages. The new model compiles and links with CUDA
> 12.8; its tokenizer is checked on the CPU, and `python/cost_model.py` loads a model saved in its layout and makes
> the same rows as the training. It has not run on a GPU yet.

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
  - [Building the kernel's copies](#building-the-kernels-copies)
  - [Timing a setting](#timing-a-setting)
  - [Speed and the FP8 peak](#speed-and-the-fp8-peak)
  - [The cost model](#the-cost-model)
  - [Training](#training)
  - [Validation](#validation)
  - [Saving the model](#saving-the-model)
- [Using a trained model](#using-a-trained-model)
- [Comparing with nanochat](#comparing-with-nanochat)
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
| NVIDIA driver | 535 or later | NVML's `nvmlDeviceGetCurrentClocksEventReasons`, which tells why the GPU holds its clocks back. |
| A C++17 compiler and make | g++, GNU make | Build and run the host programs and the test. |
| CPU cores | 28 | The build runs one nvcc per core; fewer cores only make it slower. |
| Disk | about 3 GB free | The 2,560 object files of one kernel's build, and its data set (78 MB). |

There is nothing to install besides these: the one third-party library, nlohmann/json, is in `third_party/`.

## Quick start

From the repository's root, on a machine with an H100:

```sh
export PATH=/usr/local/cuda/bin:$PATH

# 0. Check dictionary.json against the configs (a second).
make test

# 1. Write the data set: 6,000 settings of the kernel, each knob's value picked by its probability (a second).
#    Each run picks anew: with build_mode data_set, build again after it.
make data

# 2. Build the kernel's copies, all 2,560 by default (build_mode in tuner/config.h), and link the program.
make build

# 3. Pretrain the model on timed settings, then train it with GRPO (hours), in a session that outlasts
#    the connection.
mkdir -p logs
tmux new-session -s qkv "make train 2>&1 | tee logs/qkv_train.log"
```

Each target compiles the program it runs into `build/` first: `make train` builds the training program,
`build/train_cost_model`, when it changed. `make relink` links the kernel's timing program again after a change to
`tools/time_kernel_settings.cu` alone, `make chm` compiles the help file, `docs/ATFormer.chm`, from its pages, and
`make clean` deletes `build/`.

Reattach to the run with `tmux attach -t qkv`. The model is saved to `models/qkv_8bit_baseline/` every 100 steps and
at the end. To tune another kernel, change `built_kernel_name` in `tuner/config.h` and run the steps again: the
Makefile reads the kernel's name from there.

What each step prints:

```text
$ make test
ok: dictionary.json fits the 15 kernels' knobs, every token is used and the ids have no gap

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
 kernels_build_config.json     data_set_config.json        dictionary.json
 (each knob: compiled           (each knob's values)       (a token id for each
  or launched)                         │                     kernel, knob value
        │                              │                     and field)
        ├──────────────┬───────────────┤                            │
        ▼              ▼               ▼                            │
  build_kernel   (compiled knobs)  write_data_set                   │
  one object file per                6,000 settings, by probability │
  compiled combination,              data/<kernel>.csv              │
  its ptxas report in its log               │                       │
        │                                   ▼                       ▼
        ▼                         build/train_cost_model, the training program ──────────────────────┐
  build/<kernel>/<kernel>         (train_cost_model.cu)                                              │
  the timing program,  ◄ a setting ─ pretraining, each step:                                         │
  run as a worker      ─ its time ►    time the next rows until 256 ran                              │
  (time_kernel_settings.cu);  and      hide a random share of each row's knobs and fields            │
  a new one after a crash;    the      one step: fill in the hidden knobs                            │
                              GPU's  GRPO, each step:                                                │
                              state    64 groups of 4: the model fills in their hidden knobs         │
                                       time the 256 settings; one step toward the faster ones        │
                                     every 100 steps: fill in and time 10 validation settings        │
                                     every 100 steps: save models/<kernel>/  ◄───────────────────────┘
```

Four programs do the work, each a single source file:

| Program | Source | Runs on | Does |
| --- | --- | --- | --- |
| `write_data_set` | `tools/write_data_set.cpp` | CPU | Writes the kernel's data set of settings. |
| `build_kernel` | `tools/build_kernel.cpp` | CPU, every core | Builds the kernel's copies, one for each combination of its compiled knobs `build_mode` asks for, and links them with the timing program. |
| `<kernel>` (the timing program) | `tools/time_kernel_settings.cu` | GPU | Runs as the training program's worker: makes the kernel's inputs once, then times each setting it is sent and sends back how its run ended and the GPU's state after it. |
| `train_cost_model` (the training program) | `tools/train_cost_model.cu` | GPU | Pretrains the cost model on settings it times through the timing program, trains it with GRPO on settings it fills in itself, validates and saves it. |

### Diagrams

Each main flow is drawn as a UML 2.5 activity diagram in `docs/`, written in PlantUML, with the SVG it renders beside
it. A file's number is its place in the reading order. Start with 0, the whole tuner: each of its steps carries the
number of the diagram that draws it. A diagram of a step inside another adds a part to its number: 4.1 draws one step
of 4.

![The tuner, from make test to a trained model](docs/0_pipeline_activity_diagram.svg)

| Number | Diagram | Draws |
| --- | --- | --- |
| 0 | [The tuner](docs/0_pipeline_activity_diagram.svg) | The six steps in order, and how `build_mode` orders `make data` and `make build`. |
| 1 | [make test](docs/1_test_dictionary_activity_diagram.svg) | The check of `dictionary.json` against the configs. |
| 2 | [make data](docs/2_write_data_set_activity_diagram.svg) | How the data set's settings are picked, each knob's value by its probability. |
| 3 | [make build](docs/3_build_kernel_activity_diagram.svg) | Which copies are built, how they build at once, and the link. |
| 4 | [make train](docs/4_train_cost_model_activity_diagram.svg) | The two stages: pretraining on timed batches, GRPO on settings the model fills in; validation and saving. |
| 4.1 | [Timing a setting](docs/4_1_time_kernel_setting_activity_diagram.svg) | One setting sent to the timing worker and its time and the GPU's state read back: each way it can fail and be trained on, the one way it is skipped, and the new worker after a crash. |
| 5 | [python/cost_model.py](docs/5_cost_model_activity_diagram.svg) | Loading a saved model and writing the setting for a shape, one knob at a time. |
| 6 | [python/compare_with_nanochat.py](docs/6_compare_with_nanochat_activity_diagram.svg) | The model's setting for a shape and nanochat's, read from the kernel's file, timed in turns through the timing program. |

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

### Help file

Every function written here, and every program, has a page in `docs/ATFormer.chm`, a Windows help file: double-click
it. Its Contents tab walks the repository's folders and files down to each function, its Index tab finds a function by
its name, and its Search tab finds a word in any page. A file's page lists its functions; a function's page gives what
it does, each parameter's meaning, what it returns, the errors it can give, and the functions it calls and that call
it. A copy downloaded from the web opens with blank pages until it is unblocked: right-click it, Properties, Unblock.

Its project in `docs/chm/` is laid out as HTML Help projects usually are: the project (`ATFormer.hhp`), the contents
tree (`ATFormer.hhc`) and the index (`ATFormer.hhk`) at its root, the stylesheet in `styles/`, and the pages, written
by hand, in `html/`: `functions/` one for each function, `programs/` one for each program, and `files/` the
repository's own folders, with a page for each folder (`index.htm`) and for each source file
(`files/tuner/data_set.h.htm`). After a change, compile the help file again with `make chm`, which needs `chmcmd`, Free
Pascal's CHM compiler (`sudo apt install fp-utils` on Ubuntu); Microsoft's `hhc.exe` compiles the same
`docs/chm/ATFormer.hhp`. A change to a function changes its page in the same commit.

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

Only `attention_output_8bit_baseline.cuh`, `qkv_8bit_baseline.cuh`, `mlp_up_8bit_baseline.cuh`,
`mlp_down_8bit_baseline.cuh`, `qkv_input_grad_8bit_baseline.cuh` and `mlp_up_input_grad_8bit_baseline.cuh` have
their entries so far, so only they can be built; the other 9 get theirs next.

Each kernel multiplies its two sides in FP8 E4M3, each side with one float scale, on the tensor cores (WGMMA), with
tiles loaded by TMA into shared memory, and adds the sums in float registers. A producer warpgroup only loads tiles;
one or two consumer warpgroups only multiply.

`kernels_build_config.json` lists 15 kernels, one for each layer of the model the kernels train and each direction:

| Kernel | m | n | k | Trained now |
| --- | --- | --- | --- | --- |
| `qkv` | 16,384 | 1,536 – 15,360 | 512 – 5,120 | yes (run above) |
| `attention_output` | 16,384 | 512 – 5,120 | 512 – 5,120 | yes |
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

`write_data_set` writes `data/<kernel>.csv`: `data_set_settings`, 6,000, of the kernel's settings, each a different
combination of one value of every knob. Each knob's value is picked at random by its probability: a Gaussian over the
values' places in the knob's list, centered on the list's middle, with the places' own spread, so the middle values
come up more often than the ends. Each run starts from a new random seed, so each data set is a new pick. For
`attention_output_8bit_baseline` that is 6,000 of its 8,960,000 settings, and the knobs' values have these chances:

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
reads them in order, from the top, and each row is used once. When the rows run out, the pretraining ends and GRPO
starts: 6,000 settings fill about 23 steps of 256.

Each size knob lists 10 sizes, spread evenly in log2 between its smallest and its largest, all multiples of 64, so
`qkv` has 100 shapes. [Diagram 2](docs/2_write_data_set_activity_diagram.svg) draws how the settings are picked.

### Building the kernel's copies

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
  `attention_output_8bit_baseline`'s 6,000 settings form about 1,960 groups, most picks between 1,930 and 1,990, so
  about three quarters of its 2,560 copies are built, in about three quarters of the time.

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
   kernel's flags (`--options-file build/attention_output_8bit_baseline/kernel_flags.txt`), passes each compiled knob
   as a macro (`-DKNOB_ROW_GROUPS=2`), and compiles the copy file into its own object file (`-c`), with nvcc's output
   in a log beside it. The log holds ptxas's report too (`-Xptxas -v`): each kernel function's registers, spills, stack
   and static shared memory. Besides the kernel, a copy holds about 20 small kernels from the shared headers, which
   round, convert and fill, so the numbers that go into each setting's row are those of the function the kernel's
   `main_kernel` names (`attention_output_8bit_kernel`). Each object file adds its copy of the kernel to a table the
   timing program looks settings up in. As each copy ends, it prints a line: the copy, whether it built, how long nvcc
   took, and how long the whole build has run and has left:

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

- in training, in either stage, **1 timed run** and no warmup: a thirteenth of the runs the validation takes, for a
  little more noise, which the model learns through;
- in the validation, where each shape has only the one setting the model writes, **3 warmup runs**, not counted, then
  **10 timed runs**, whose mean is the setting's time.

Each run is timed on the GPU with CUDA events. If any run takes longer than **20 ms**, the setting is marked
`too_slow` and timed no more: the pretraining skips it, and GRPO rewards it 0.

Right after a setting's runs, the worker reads the GPU's state through NVML: its SM and memory clocks, the power it
draws and may draw, its temperature, and the worst reason it holds its clocks back (power, heat, or none). It sends
them back with the setting's time, and they go into the setting's row as fields.

A setting that fails is data, not an error: the pretraining trains on it, its row holding how it failed, 0 TFLOP/s and
no milliseconds, and GRPO rewards it 0, so the model learns to avoid such settings. It fails in one of four ways:

- `compile_failed`: its copy did not build, so it is not run;
- `launch_failed`: the launch fails, and the worker goes on;
- `crashed`: the kernel crashes the GPU. The worker answers `crashed` and exits, or dies before it answers, and the
  training program starts a new one;
- a hang: the worker gives no answer within **10 s**. The training program ends it, counts the setting as `crashed`
  and starts a new one.

A crash is taken to come from the copy, what it was built with, so the training program remembers each copy that
crashed, prints a `crashed` line for it, and counts the copy's later settings as `crashed` without running them: each
copy costs at most one new worker. Each pretraining step keeps timing the data set's next rows until 256 settings are
timed.
[Diagram 4.1](docs/4_1_time_kernel_setting_activity_diagram.svg) draws these steps, and how a built copy is found for a
setting's compiled knobs.

The GPU's SM clock is left free, as it is when the kernels run in training. The clock moves a little with power and
heat (1,725 – 1,755 MHz in the first run, at 265 – 305 W), and a setting's time moves with it; this noise is accepted
rather than locking the clock to a speed the kernels never run at.

### Speed and the FP8 peak

A setting's speed is its TFLOP/s, 2 × m × n × k / time. GRPO's reward and the validation compare it with the peak:

```text
peak  = SMs × 8,192 FP8 operations per SM per clock × the GPU's top SM clock
```

8,192 is 4 tensor cores × 1,024 FP8 multiply-adds × 2 operations, without sparsity. The SM count and the top clock
are read from the GPU, so the peak is right for any H100: on an H100 PCIe, 114 × 8,192 × 1,755 MHz = 1,639 TFLOP/s.

### The cost model

The model reads a setting as a row of tokens, some of them hidden, and fills in its hidden knobs.

**Tokens.** A row is one token for the kernel, one for each knob, then one for each field `dictionary.json` names:

| Part | Fields | Known |
| --- | --- | --- |
| Categories | `roofline_bound` | before the run |
| Numbers | the copy's compile numbers from ptxas; the product's operations, fewest bytes and their ratio; the GPU's SMs, L2, top clock, FP8 peak, bandwidth, driver and CUDA versions | before the run |
| Categories | `status`, `throttle_reason` | only after the run |
| Numbers | `milliseconds`, `tflops`, the GPU's state | only after the run |

A `qkv` setting is 1 + 12 knobs + 25 fields = **38 tokens**.

**Hidden tokens.** The kernel and the sizes m, n and k are always shown. Any other knob, and any field, can be hidden:
it then goes in as its **hidden token**, whose id says which knob or field it is and nothing of its value. Each knob
but the sizes, each category and each number has one. A field with no value, such as a crashed setting's milliseconds,
goes in as its hidden token too. Which tokens are hidden changes from row to row:

- in the pretraining, each row draws two chances, each from 0 to 1: one hides each of its other knobs at random, the
  other each of its fields. Some rows hide almost nothing and others almost everything, so the model learns to fill a
  knob in from whatever the row still shows;
- in GRPO, each group hides a random share of its knobs and every field, since its settings have not run;
- in the validation, every knob but the sizes and every field is hidden: the model writes the whole setting.

[docs/dictionary_tokens.md](docs/dictionary_tokens.md) explains each token: what it means, where its value comes from,
and when it is hidden.

A shown knob's value is one token. `dictionary.json` gives each value of each knob its own token id (`stages` 3 and
`cluster` 2 are different tokens), so the model learns what each value does. The sizes m, n and k are different: each
has one token id whatever its size, and the size goes in as a number,

```text
normalized size = (log2(size) − 12) / 2
token row       = embedding_table[size knob's id] + normalized size × value_weight[size knob's id]
```

so a size the model never saw still lands between the sizes beside it. A shown number goes in the same way, as
(log2(1 + number) − mean) / spread, its mean and spread over the first pretraining batch. A number needs its own hidden
token, since a shown number's 0 means exactly its mean.

**Blocks.** The tokens go through 3 transformer blocks. Each block is a layer norm, **bidirectional** attention (a
setting's tokens are a set, with no order, so every token sees every other one and there are no positions), a
residual add, a layer norm, an MLP (128 → 512 → GELU → 128) and a residual add. Every product runs in 8 bits on the
tensor cores, and attention's query, key and value are rounded to E4M3 too.

**Head.** After the last block, every token's row goes through a final layer norm, a linear layer and GELU
(128 → 128), the readout, then the **category head**, a linear layer that gives each token a logit for each of the
knobs' 52 values. At a hidden knob, the softmax over its own knob's values only is the model's choice: for `stages`,
the chances of 1, 2, 3 and 4.

**Filling in knobs.** The model fills a setting's hidden knobs in one at a time. Each pass runs the model over the
setting as it stands and writes the hidden knob whose likeliest value it is surest of; the next pass sees that knob.
A knob that depends on another, as `in_flight` does on `stages` (at most `stages` − 1), is so written once the other is.

| Part | Tensors | Parameters |
| --- | --- | ---: |
| Token embedding | `embedding_table` {147, 128}, `value_weight` {147, 128} | 37,632 |
| Each of 3 blocks | layer norms {128} × 4, `qkv` {384, 128} + bias, attention output {128, 128} + bias, MLP up {512, 128} + bias, MLP down {128, 512} + bias | 198,272 each |
| Head | final layer norm {128} × 2, readout {128, 128} + bias, category weight {52, 128}, category bias {52} | 23,476 |
| **Total** | 44 tensors | **655,924** |

vocab_size, 147, is the largest token id in `dictionary.json` + 1. The category bias is padded to a multiple of 4,
because AdamW steps a tensor 4 values at a time; 52 is one already.

### Training

The model is trained in two stages, one after the other. [Diagram 4](docs/4_train_cost_model_activity_diagram.svg)
draws them.

**Pretraining** teaches the model to fill in knobs. There is no fixed training set: each step times the data set's
next settings until 256 are timed, hides a random share of each row's knobs and of its fields, and trains one step on
them: the loss is the mean cross entropy of the model's choice at each hidden knob.
Every timed setting is used for exactly one step. The number of steps follows **Chinchilla's rule** (Hoffmann et al.,
2022), about 20 training tokens for each of the model's parameters:

```text
steps = parameters × 20 / (tokens a setting × settings a step)
      = 655,924 × 20 / (38 × 256) = 1,348 steps, 345,088 settings
```

**GRPO** (Shao et al., 2024) then teaches it to fill knobs in with fast values. Each step makes 64 groups of 4
settings. A group starts from one data set setting picked at random, and hides a random share of its knobs (at least
one) and every field. The model fills each setting's hidden knobs in, drawing each value at random by its chances, so
the 4 settings of a group come out different. The 256 settings are timed, and each one's reward is its TFLOP/s over
the FP8 peak, 0 for a setting that failed or ran too slow. A setting's advantage is its reward less its group's mean:

```text
group:   stages 4 → 600 TFLOP/s   stages 2 → 300   stages 3 → 450   stages 4 → 550
reward:  0.37                     0.18             0.27             0.34          mean 0.29
advantage: +0.08                  −0.11            −0.02            +0.05
```

Each choice the model made is trained on the row as it stood when it made it, with the loss at the chosen knob
scaled by its setting's advantage: a choice in a setting faster than its group becomes likelier, one in a slower
setting less likely. The knobs the group was given have no loss. The advantage is not divided by the group's spread,
as GRPO first did (Liu et al., 2025): each setting is timed with one run, and in a group whose settings run alike the
division would turn the timing's noise into full-size pushes.

| Setting | Pretraining | GRPO |
| --- | --- | --- |
| Steps | 1,348, by Chinchilla's rule | 300 |
| Batch | 256 settings | 64 groups of 4 settings |
| Loss | Mean cross entropy over the hidden knobs | Cross entropy at each choice, scaled by its setting's advantage |
| Peak learning rate | 1e-3 | 1e-4 |
| Schedule | Linear warmup over 200 steps, then half a cosine down to 0 | The same shape, over 20 warmup steps |

Both use AdamW, its first and second moments in FP8 E4M3 (one float scale per warp) and float master weights, with
β1 0.9, β2 0.95, ε 1e-8, weight decay 0.01 and the gradients' global norm clipped to 1.0. The model starts from a
normal distribution, standard deviation 0.02, seed 2. AdamW's step counter starts at 1, as its bias correction needs,
and goes on counting through GRPO.

### Validation

Before the training starts, the program picks **10 validation shapes** the model never trains on: each of m, n and k
is picked at random (seed 5) as a multiple of 64 between its list's smallest and largest value, but not in the list. A
size with one listed value (m for `qkv`) keeps it.

Every 100 steps of either stage and at the end, the model writes a setting for each shape: it fills in every knob but
the sizes, the likeliest value each time. Those 10 settings are timed, with 3 warmup and 10 timed runs each, and the
program prints **pick**: how close to the FP8 peak they come, their mean over the shapes. It prints nothing else: a
shape's best setting is unknown without timing all of its settings.

### Saving the model

The model is saved every 100 steps, right after each validation, and once more at the end, so a run stopped once the
validation stops rising keeps the model it last measured. It goes to a folder kept the way Hugging Face keeps a
model, as the main branch's `export_safetensors.py` writes nanochat's:

```text
models/qkv_8bit_baseline/
├── model.safetensors   every parameter, by name, in bfloat16
├── config.json         the kernel, the knobs in token order, the model's sizes, how sizes and numbers are normalized,
│                       a row's tokens, the step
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
| `category.weight`, `.bias` | {52, 128}, {52} |

A weight is `{out, in}`, as `torch.nn.Linear` keeps it. For `qkv` that is 44 tensors, 655,924 parameters.

`config.json` for `qkv`:

```json
{
  "kernel": "qkv_8bit_baseline",
  "step": 500,
  "knob_names": ["m", "n", "k", "block_rows_per_group", "blocks", "row_groups", "columns", "stages", "cluster",
                 "producer_registers", "in_flight", "promotion_steps"],
  "vocab_size": 147,
  "embedding_dim": 128,
  "block_count": 3,
  "head_size": 128,
  "layer_norm_epsilon": 1e-05,
  "size_log2_mean": 12.0,
  "size_log2_spread": 2.0,
  "row_tokens": 38,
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

`python/cost_model.py` loads a saved model folder into PyTorch and uses it without a build or a kernel: given a shape,
it writes the setting of the other knobs the model takes to run fastest, as the validation does. It needs no GPU. The
training runs on this project's own CUDA kernels because its speed matters; using a trained model does not, so the
file builds the same model from PyTorch's own layers (`nn.Embedding`, `nn.TransformerEncoder` with pre-norm blocks and
no mask, `nn.LayerNorm`, `nn.Linear`) and loads the saved weights into them.
[Diagram 5](docs/5_cost_model_activity_diagram.svg) draws its command-line run.

```sh
pip install -r python/requirements.txt
python python/cost_model.py --model models/attention_output_8bit_baseline --shape 16384 4736 832
```

It makes the setting's row as the training does, with every knob but the sizes and every field hidden, and fills the
knobs in one at a time: each pass writes the hidden knob whose likeliest value the model is surest of. It prints the
setting, then the knobs in the order it filled them in, each with the chance the model gave its value. No model has
been trained this way yet, so the numbers below only show the form:

```text
attention_output_8bit_baseline at m 16384 n 4736 k 832, model of step 1072:
  m 16384 | n 4736 | k 832 | block_rows_per_group 16 | blocks 256 | row_groups 2 | columns 128 | stages 4 | ...
filled in, in this order:
  1. row_groups 2, chance 99.0%
  2. columns 128, chance 88.4%
  ...
```

From Python:

```python
import sys; sys.path.insert(0, "python")
from cost_model import CostModel

cost_model = CostModel.load("models/attention_output_8bit_baseline")   # device="cuda" to run it on a GPU
setting, choices = cost_model.fill_setting(m=16384, n=4736, k=832)
print(setting)                                       # {"m": 16384, "n": 4736, "k": 832, "block_rows_per_group": 16, ...}
for knob_name, knob_value, chance in choices:        # in the order the model filled them in
    print(knob_name, knob_value, f"{100 * chance:.1f}%")
```

| Method | Gives |
| --- | --- |
| `CostModel.load(folder, device="cpu")` | The trained model from a saved folder, its weights in float32: an `nn.Module`. |
| `fill_setting(m, n, k)` | The setting the model writes for the shape, a dict of every knob's value, and its choices in order, each (knob, value, chance). |
| `tokenize(setting, hidden_knob_names)` | A setting's row as token ids and token values, the hidden knobs and every field as their hidden tokens. |
| `cost_model(token_ids, token_values)` | Each token's logits for every knob value. |

The file runs the products in float32 where the GPU runs them in 8 bits, so its chances differ from the training's by
about the rounding, which can now and then change a close choice. The setting is not timed: the model can still write
a setting whose copy did not build, so check its compiled knobs' copy is in `build/<kernel>/objects.txt` before using
it.

## Comparing with nanochat

`python/compare_with_nanochat.py` answers whether the model is worth using: at the shape nanochat runs a kernel at, is
the setting the model writes faster than the one nanochat's main branch runs? It loads a saved model, lets it write its
setting for the shape as `cost_model.py` does, and reads nanochat's setting from the kernel's own file: each knob's
`#define`, named for main's kernel, the kernel's name without `_baseline` in capitals, then the knob's
(`ATTENTION_OUTPUT_8BIT_STAGES`). It times both through the kernel's timing program, run as a worker as the training
runs it, so it runs from the repository's root on the machine that ran `make build`, with the data set still in
`data/`. [Diagram 6](docs/6_compare_with_nanochat_activity_diagram.svg) draws it.

```sh
python python/compare_with_nanochat.py --model models/attention_output_8bit_baseline --shape 16384 1536 1536
```

nanochat's 8-bit training of nanochat-d24 runs `attention_output` at m 16,384 (8 rows of 2,048 tokens), n 1,536 and
k 1,536. Each size must be at most its knob's largest value in `data_set_config.json`, the size the timing program makes
its inputs at. The two settings take turns for 5 rounds, so a change in the GPU's clock over the run falls on both
alike; each round gives a setting 3 warmup and 10 timed runs, as the validation does, and a setting's time is the
median over its rounds. It prints the form below; a ratio above 1 means the model's setting is the faster. The numbers
only show the form:

```text
attention_output_8bit_baseline at m 16384 n 1536 k 1536, the model of step 311
each setting timed 5 times, 3 warmup + 10 timed runs each, the two taking turns
model     block_rows_per_group 1 | blocks 0 | row_groups 2 | columns 128 | stages 4 | ... | producer_registers 96 | ...
          0.1050 ms, from 0.1000 to 0.1100 | 730.0 TFLOP/s | 44.5% of the FP8 peak
nanochat  block_rows_per_group 1 | blocks 0 | row_groups 2 | columns 128 | stages 4 | ... | producer_registers 24 | ...
          0.1200 ms, from 0.1200 to 0.1200 | 640.0 TFLOP/s | 39.0% of the FP8 peak
the model's setting runs 1.14 times as fast as nanochat's
```

## Reading the log

The training program first prints its setup:

```text
kernel   qkv_8bit_baseline | data set data/qkv_8bit_baseline.csv | 12 knobs, 9 of them filled in by the model
model    3 blocks | embedding_dim 128 | vocab_size 147 | 655924 parameters | category head 52 knob values
row      38 tokens: the kernel, 12 knobs, 25 fields | a hidden knob or field goes in as its hidden token
pretrain 1348 steps x 256 settings = 345088 settings | 20 tokens a parameter | each row hides a random share of its knobs and another of its fields; the loss is on the hidden knobs
grpo     300 steps x 256 settings = 76800 settings | groups of 4: a data set setting with a random share of its knobs and every field hidden, filled in by sampling | reward TFLOP/s / FP8 peak
lr       pretraining peak 1.00e-03, 200 warmup steps | grpo peak 1.00e-04, 20 warmup steps | each then a cosine down to 0.00e+00
adamw    beta1 0.900 | beta2 0.950 | eps 1e-08 | weight decay 0.010 | gradient norm clipped at 1.00
timing   training 0 warmup + 1 timed runs a setting | a failed setting trained at 0 TFLOP/s, rewarded 0 | a step printed every 1 steps
val      10 shapes never trained on, every 100 steps | every knob but the sizes filled in, the likeliest value each time | 3 warmup + 10 timed runs
gpu      114 SMs | L2 50 MB | SM clock free, top 1755 MHz | FP8 peak 1639.0 TFLOP/s at the top clock | memory 2039 GB/s
init     model seed 2 | train seed 7 | validation seed 5 | init std 0.020 | sizes as (log2 - 12.0) / 2.0 | numbers as (log2(1 + x) - mean) / spread, over the first batch
```

Then four kinds of lines. The new model has not run yet, so the numbers below only show each line's form:

```text
step    500 | loss 0.9120 | norm 0.1665 | lr 9.83e-04 | 3.03 ms | 84427 settings/s
grpo    900 | loss -0.0012 | settings at 31.2% of the FP8 peak | norm 0.0412 | lr 8.12e-05 | 9.10 ms
val      step    900 | pick 30.5% of the FP8 peak, the mean over 10 shapes never trained on
saved    models/qkv_8bit_baseline after step 500
```

| Line | Printed | Field | Meaning |
| --- | --- | --- | --- |
| `step` | every pretraining step | `loss` | The batch's mean cross entropy at its hidden knobs, before the step. |
| | | `norm` | The norm of all the gradients together, before clipping. Above 1.0 it was clipped. |
| | | `lr` | The learning rate the step used. |
| | | `ms`, `settings/s` | How long the model's own step took, and the settings a second that makes. Timing the batch's settings, most of each step, is not counted. |
| `grpo` | every GRPO step, numbered on from the pretraining's | `loss` | The advantage-weighted cross entropy of the step's choices; it moves around 0 and says little. |
| | | `settings at` | The percent of the FP8 peak the step's 256 settings reach, their mean: it rises as the model learns to fill in faster values. |
| | | `norm`, `lr`, `ms` | As in `step`. |
| `val` | every 100 steps and at the end | `pick` | The percent of the FP8 peak the model's settings for the validation shapes reach, their mean (see [Validation](#validation)). |
| `saved` | every 100 steps and at the end | | The model was saved to this file. |

When a copy crashes the GPU, a `crashed` line names the copy, by its compiled knobs' values, and the setting that
crashed it. The worker's own messages, such as its errors, come out in the same log.

## Configuration

Every setting lives in `tuner/config.h` or in one of the three JSON files in `configs/`:

| File | Holds |
| --- | --- |
| `tuner/config.h` | Every constant the programs use: paths, the kernel to build, nvcc's flags, the data set's size, the model's size, the training's settings, the timing. |
| `kernels_build_config.json` | Each kernel's file, entry, main GPU function (`main_kernel`) and knobs, whether each knob is `compiled` or `launched`, and the bytes of each value it reads and writes (`input_value_bytes`, `output_value_bytes`). |
| `data_set_config.json` | Each knob's values, for each kernel. The data set is picked from them by probability, and the builder builds every compiled combination, or only those the data set's settings use. |
| `dictionary.json` | The token id of each kernel, each knob value, each size knob, and each field of a row: its categories' values and its numbers, known before a run and only after one; and the hidden token of each knob but the sizes, each category and each number. |

The constants of `config.h` most often changed:

| Constant | Value | What it sets |
| --- | --- | --- |
| `built_kernel_name` | `"qkv_8bit_baseline"` | The kernel `write_data_set` and `build_kernel` work on. |
| `build_mode` | `BuildMode::all` | Which copies `build_kernel` builds: `all`, every combination of the compiled knobs; `data_set`, one for each group of the data set's settings with the same compiled knobs. |
| `data_set_settings` | 6,000 | Settings in the data set. |
| `embedding_dim` | 128 | Numbers in each token's row; a whole number of 128-wide attention heads. |
| `block_count` | 3 | Transformer blocks. |
| `batch_settings` | 256 | Settings a training step, in either stage; a multiple of 16 and of `grpo_group_settings`. |
| `tokens_per_parameter` | 20 | Chinchilla's rule, which sets the number of pretraining steps. |
| `adamw_learning_rate` | 1e-3 | The pretraining's peak learning rate. |
| `warmup_steps` | 200 | The pretraining's steps of linear warmup. |
| `min_learning_rate` | 0 | The learning rate at each stage's last step. |
| `grpo_steps` | 300 | GRPO's steps. |
| `grpo_group_settings` | 4 | Settings a GRPO group, which the model fills in from the same data set setting. |
| `grpo_learning_rate`, `grpo_warmup_steps` | 1e-4, 20 | GRPO's peak learning rate and steps of linear warmup. |
| `train_warmup_run_count`, `train_timed_run_count` | 0, 1 | Runs of each training setting. |
| `validation_warmup_run_count`, `validation_timed_run_count` | 3, 10 | Runs of each validation setting. |
| `max_run_milliseconds` | 20 | A setting with a run slower than this is timed no more: the pretraining skips it, GRPO rewards it 0. |
| `worker_start_seconds`, `worker_reply_seconds` | 120, 10 | How long the training program waits for a new worker to be ready, and for its answer about a setting. |
| `validation_shape_count` | 10 | Shapes the validation measures the model at. |
| `validation_every` | 100 | Steps, of either stage, between validations. |
| `save_model_every` | 100 | Steps between saves. |
| `print_loss_every` | 1 | Steps between `step` and `grpo` lines. |
| `train_seed`, `validation_seed`, `cost_model_seed` | 7, 5, 2 | What the rows hide and the values GRPO draws; the validation shapes; the model's first parameters. |

Changing a knob's values in `data_set_config.json` needs a new data set, and a new build if the knob is compiled. A
new value also needs a token id in `dictionary.json`, and a new knob its hidden token too; vocab_size follows from
that file.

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
│   ├── category_head.cuh, cross_entropy_loss.cuh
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
│   ├── kernel_setting_row.h       fills a setting's row: its run, its copy, its shape, the GPU
│   ├── kernel_runs/               one run file for each kernel (attention_output_8bit_baseline_run.cuh)
│   └── structures/                the tuner's structures, one file each; Error.h and Enums.h at the top
│       ├── build/                 what the builder reads and makes (Knob, KernelBuildConfig, KernelObjectFile,
│       │                          KernelCopyBuildResult, BuildMachine)
│       ├── run/                   a setting, its inputs, how its run ended, its row, the workers (KernelSetting,
│       │                          *KernelInput, TimingRequest, TimingWorker, KernelSettingRow)
│       ├── cost_model/            the model and its tokens (CostModelParameters, ...Activations, Tokenizer,
│       │                          RowToken, NumberStatistic)
│       └── train/                 what training keeps and reports (CostModelTrainState, TrainBatch,
│                                  FilledKernelSetting, KnobDistribution, results)
├── tools/                         the programs, one file each
│   ├── write_data_set.cpp         writes a kernel's data set
│   ├── build_kernel.cpp           builds a kernel's copies and links its timing program
│   ├── time_kernel_settings.cu    the timing program: times the settings it is sent, as the training's worker
│   └── train_cost_model.cu        pretrains the cost model on settings it times through the worker,
│                                  trains it with GRPO, validates and saves it
├── python/
│   ├── cost_model.py              loads a saved model and writes the setting for a shape, in plain PyTorch
│   ├── compare_with_nanochat.py   times the model's setting for a shape against nanochat's, through the worker
│   └── requirements.txt
├── tests/
│   └── test_dictionary.cpp        checks dictionary.json against the configs
├── configs/                       kernels_build_config.json, data_set_config.json, dictionary.json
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
│   ├── 5_cost_model_activity_diagram.puml              step 5, python/cost_model.py
│   ├── 6_compare_with_nanochat_activity_diagram.puml   step 6, python/compare_with_nanochat.py
│   ├── dictionary_tokens.md                            every token of dictionary.json, and where its value comes from
│   ├── ATFormer.chm                                    the help file: a page for each function and program
│   └── chm/                                            the help file's project: ATFormer.hhp, .hhc (contents) and
│       ├── styles/                                     .hhk (index); its stylesheet; its pages, written by hand:
│       └── html/                                       functions/, programs/, and files/ as the repository's folders
├── Makefile                       test, data, build, relink, train, chm, clean
├── data/                          written: <kernel>.csv
├── models/                        written: <kernel>/ with model.safetensors, config.json, dictionary.json
├── build/                         written: the programs, and <kernel>/ with its object files, logs and timing
│                                  program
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
   name of the GPU function that does its work (`main_kernel`), the bytes of its values (`input_value_bytes`,
   `output_value_bytes`) and knobs, their values to
   `configs/data_set_config.json`, and a token id for the kernel and for each new knob value, and a hidden token for
   each new knob, to `configs/dictionary.json`. `make test` says which values still have no token id.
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
| `error: a command failed: build/<kernel>/<kernel>` | The timing worker could not start, or met an error of its own; its message is printed just above. Run `make build` if the timing program is missing. |
| The run stops before the last step | The data set ran out of rows. Settings that are too slow are skipped: write the data set with a larger `data_set_settings`. With `build_mode` `data_set`, after a new `make data`, run `make build` again, or the new data set's copies are trained on as `compile_failed`. |

## Limitations

- Only `qkv` has been trained, and only for 520 of its 3,853 steps. The other trained kernels are ready but not run.
- The validation knows only how fast the model's settings run, not how far they are from each shape's best, which
  only timing every setting of the shape would tell.
- m is fixed at 16,384 for every kernel but the weight gradients, so the model learns only n and k.
- Times are taken with the SM clock free. The noise is small but real, and the peak assumes the top clock, which the
  GPU does not always hold under load.
- The tuner trains the model and reports how fast its settings run at the validation shapes; it does not yet write
  out a setting for each shape for the kernels to use.
- The `head` and `_weight_grad` kernels keep one value for each knob and are not tuned.
- Settings over 20 ms are skipped, so the model has never seen them; it may predict them too fast.
- A crash is taken to come from the copy, so when a crash depends on a launched knob or the shape, the copy's other
  settings are trained on as crashed too.
- A training setting is timed with one run, so its time carries the clock's noise in full.
- A hidden knob chooses among every value `dictionary.json` gives the knob, some of which only other kernels take
  (`columns` 256 is `mlp_up`'s alone). The pretraining never shows a kernel such a value, so the model learns to give it
  almost no chance, and a GRPO setting that takes it does not build and is rewarded 0.
- GRPO trains on settings timed with one run, so a group's advantages carry the clock's noise.
- GRPO's settings and steps (300 steps, groups of 4, peak learning rate 1e-4) are a first guess, not yet tried.
- `input_value_bytes` and `output_value_bytes` are set by hand from what each kernel reads and writes, and the fewest
  bytes they give leave out the scales the 8-bit kernels read beside their values.
- ptxas's numbers are taken from the function `main_kernel` names; a kernel whose work is split between two GPU
  functions, as the weight gradients' main kernel and their sum of splits, is described by the main one alone.

## References

- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla),
  2022: the number of training tokens for a model's size.
- Chen et al., [Learning to Optimize Tensor Programs](https://arxiv.org/abs/1805.08166) (AutoTVM), 2018: a learned
  cost model of a kernel's knobs.
- Shao et al., [Tensor Program Optimization with Probabilistic Programs](https://arxiv.org/abs/2205.13603)
  (MetaSchedule), 2022: the tuner's parts, a search space, a cost model and a measurer.
- Bai et al., ATFormer: A Learned Performance Model with Transfer Learning Across Devices for Deep Learning Tensor
  Programs, EMNLP 2023: a transformer as a kernel's cost model.
- Devlin et al., [BERT](https://arxiv.org/abs/1810.04805), 2019: a transformer trained to fill in hidden tokens.
- Nie et al., [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), 2025: hiding a share of the
  tokens drawn at random for each row, and filling them in one at a time, the surest first.
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300), 2024: GRPO, a group's samples compared with their mean.
- Liu et al., [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) (Dr. GRPO), 2025: the advantage
  without the division by the group's spread.
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass): Hopper GEMMs with WGMMA, TMA and warp-specialized pipelines.
- Karpathy, [llm.c](https://github.com/karpathy/llm.c): the file layout, a short program over small headers.
- NVIDIA, NVIDIA H100 Tensor Core GPU Architecture (white paper), 2022: the FP8 tensor cores, WGMMA and TMA.

## License

See `LICENSE`.
