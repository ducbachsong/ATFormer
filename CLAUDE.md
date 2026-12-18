# How code is written here

These rules apply to new and rewritten code. The kernels in `kernels/` still use the earlier style and move over
when they are next rewritten.

## Rules we follow

- **C++ and CUDA host code:** the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines).
  The rules below are the ones that come up most often here.
- **Comments:** the comments section of the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html#Comments).
- **CUDA kernels:** the [CUTLASS programming guidelines](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/programming_guidelines.html).
- **The tuner's layout:** the parts of [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)
  (space, search strategy, cost model, measurer, database), and the file layout of
  [llm.c](https://github.com/karpathy/llm.c): a short program file that includes small, single-purpose headers.

## Layout

- The tuner's goal: given a shape (m, n, k), the model predicts the setting of the other knobs that runs fastest
  for it. Settings are compared only within one shape; the fastest setting over all shapes means nothing.
- The repository's root holds folders by role, as the Pitchfork layout and CUTLASS do, never one named for the language:
  `kernels/` the cost model's own layers, which its training runs; `target/` the kernels the tuner tunes, the language
  model's products; `common/` the code both share (`tensor.cuh`, `cuda_common.h`, `round_8bit.cuh`); `structures/` the
  kernels' structures; `tuner/` the tuner's headers; `tools/` the programs, each one file with a `main`, named for what
  it does (`train_cost_model.cu`); `tests/` the checks `make test` runs; `python/` the code that loads and uses a saved
  model (`cost_model.py`, `compare_with_nanochat.py`); `configs/` the JSON files; `third_party/` code not written here
  (`json.hpp`, nlohmann/json); `docs/` the diagrams, a UML activity diagram of each main flow in PlantUML with the SVG
  it renders beside it (`3_build_kernel_activity_diagram.puml`), `dictionary_tokens.md`, which explains each token of
  `dictionary.json`, and the help file, `ATFormer.chm`, with the pages it is compiled from in `chm/`. What the programs
  write goes in `data/` (the data sets), `models/` (each trained model a folder: `model.safetensors`, `config.json` and
  `dictionary.json`, as Hugging Face keeps a model) and `build/`, at the root, which git ignores. The `Makefile` runs
  every step.
- A name is spelled one way everywhere: `data_set`, never `dataset` or `data-set`.
- On this branch the kernels serve the tuner's model: when the model needs a kernel to work differently, change the
  kernel's own code, rather than adding a copy, a wrapper or a workaround beside it.
- A structure a kernel uses lives in `structures/`, one file each, named for it, not inside the kernel's file: the
  kernels in `kernels/` and in `target/` alike.
- The kernels in `target/` and the tuner's own kernels never share a name. A kernel copied from nanochat's main branch
  ends in `_baseline` (`qkv_8bit_baseline.cuh`), and the configs, `dictionary.json`, `built_kernel_name`, the data set
  and the saved model all call it by that file's name.
- Kernel code written here is written once: uses that differ only in their sizes or their default knobs share one
  kernel file, named for what it works out, and structures with the same fields are one structure. The kernels in
  `target/` are not rewritten: they are main's kernels as main wrote them, one file each with its own structures,
  because the tuner tunes what nanochat's model runs. The tuner times them only through the entry at the top of each
  file, never through a rewrite or a copy of its own.
- nanochat's setting of a kernel, the one main runs it with, is the `#define`s at the top of the kernel's file in
  `target/`, each named for main's kernel and the knob (`ATTENTION_OUTPUT_8BIT_STAGES`), and is read from there
  (`compare_with_nanochat.py`), never written again in the configs: a retune on main is picked up with the file.
- A kernel can be tuned only if its file has an entry: a section at the top of the file, right after its includes
  (`attention_output_8bit_baseline.cuh`), with an entry structure and an entry function, named for the kernel
  (`AttentionOutput8bitEntry`, `attention_output_8bit_entry`). The entry structure is the one object that holds
  everything the function needs: its tensors and its launched knobs. It is made at a size (it makes random inputs and
  does, once, what must come before the timed call), gives a view of itself at a smaller size (`make_view`) without
  making anything, and sets each launched knob by its name in `kernels_build_config.json` (`set_launched_knob`), so
  the run file never needs to know which launched knobs a kernel has. The entry function takes the compiled knobs as
  its template and the entry structure as its only argument, and does what nanochat's model's own call does, calling
  the kernel's own functions (`attention_output_8bit_rounded_at`). A function that runs at fixed `#define` values
  (`attention_output_8bit`) is not an entry. The entry is the only code added to a target kernel's file, and the
  kernel's own code is left as it is. `kernels_build_config.json` names the entry (`function`, `entry`), and the tuner
  calls nothing else of the kernel's.
- A kernel file that only one other kernel file includes is folded into that file, in a section of its own, and
  deleted (`wgmma_matmul_8bit.cuh` lives inside `linear_8bit.cuh`).
- Inside `tuner/`: `config.h`, the headers that serve the programs, each named for what it works on (`data_set.h`,
  `timing.cuh`), `structures/` the structures, grouped by the part of the tuner that uses them (`build/`, `run/`,
  `cost_model/`, `train/`; `Error.h` and `Enums.h`, which every part uses, at its top) and `kernel_runs/` the run
  files, one for each kernel (`attention_output_8bit_baseline_run.cuh`). No folder is named for a vague kind
  (`helpers/`, `utils/`, `lib/`). Data files never sit beside code.
- Facts about the kernels live in data, not in code, and in two files. `configs/kernels_build_config.json` holds what
  each kernel runs and its knobs: its `file`, its entry `function`, which the tuner times, its `entry` structure, its
  `main_kernel`, the GPU function that does its work, the bytes of each value it reads and writes
  (`input_value_bytes`, `output_value_bytes`), and each knob's `run_type` (`compiled` or `launched`).
  `configs/data_set_config.json` holds each knob's `values`:
  `data_set.h` writes the data set from it, each knob's value picked by its probability, a Gaussian over its values'
  places in its list. The builder builds one copy for every combination of the compiled knobs' values, or, with
  `build_mode` `data_set` in `config.h`, groups the data set's settings by their compiled knobs' values and builds one
  copy for each group, which every setting in the group runs on. Code reads them from there and never writes the same
  fact again: no code names a kernel, its functions or its knobs.
- Each kernel has a run file of its own, because each kernel's inputs differ: `tuner/kernel_runs/<kernel>_run.cuh`,
  named for the kernel (`attention_output_8bit_baseline_run.cuh`), which the builder finds by the kernel's name, so
  `kernels_build_config.json` needs no field for it. A kernel can be built only once its run file is written. A run
  file has two parts, each marked by a heading. The first is particular to the kernel: what its input holds
  (`KernelEntry`, `KernelInput`), how its entry is made (`init_kernel_input`), which knobs are its sizes
  (`set_kernel_size`) and how its entry is viewed at a setting's sizes (`make_kernel_entry_view`). The second is the
  same in every run file, letter for letter: it loads a setting's knobs (`set_kernel_setting`), hands each launched
  knob to the entry by its name, finds the copy built for the compiled knobs, which it holds as one list of values in
  `kernels_build_config.json`'s order, and times it (`run_kernel_once`, `add_kernel_copy`). A new kernel's run file
  starts as a copy of another's, with only the first part changed. The builder writes the kernel's flags into
  `build/<kernel>/kernel_flags.txt`, all from `kernels_build_config.json`: its file and its run file put in front of
  the source (`-include`), and the names of its entry function and entry structure as macros
  (`-DKERNEL_FUNCTION=attention_output_8bit_entry`, `-DKERNEL_ENTRY=AttentionOutput8bitEntry`). It writes the kernel's
  copy file, `build/<kernel>/kernel_copy.cu`, which lists the kernel's compiled knobs' macros in that order
  (`add_kernel_copy<KNOB_ROW_GROUPS, ...>`); each build reads the kernel's flags (`--options-file`) and builds it once
  for each combination of the compiled knobs `build_mode` asks for, each into an object file (`nvcc -c`) that adds
  its copy to the run file's table. The timing program, `time_kernel_settings.cu`, is linked with the same flags, so it
  names no kernel itself.
- The training program never runs the tuned kernel: it runs the kernel's timing program as a worker, a process of its
  own that it sends each setting to and reads its time back from, one line at a time through two pipes
  (`timing_worker.h`). A kernel that crashes the GPU breaks the CUDA context of the process that ran it for good, so
  only the worker is lost: the training program sees it stop answering, or answer `crashed`, and starts a new one.
  `train_cost_model.cu` is built on its own, with no kernel's flags.
- The timing worker answers each setting with how its run ended and the GPU's state right after it, read through NVML
  (`gpu_state.h`): its clocks, power, power cap, temperature and the worst reason it holds its clocks back.
- No setting is profiled, and nothing in the tuner runs Nsight Compute: on an H100 it took about 0.73 s a setting,
  98% of a pretraining step, against 0.01 s to time it. A row holds only what the build, the run, the shape and the
  GPU give.
- Each copy's log holds ptxas's report (`-Xptxas -v`), and `compile_log.h` reads the copy's registers, spills, stack
  and static shared memory from it, for the function `main_kernel` names: the report also lists the small kernels the
  shared headers hold, and a guess, such as the function with the most registers, can pick one of those.
- No warmup data set, no rounds and no training set: `data_set.h` writes `data_set_settings` different combinations of
  the knobs' values, each knob's value picked at random by a Gaussian over its values' places in its list, centered on
  the list's middle with the places' own spread, from a new seed each run.
- The model fills in knobs, and is trained in two stages, as a language model is pretrained on text and then taught to
  answer. The pretraining teaches it to fill in hidden knobs: each step times the data set's next rows until
  `batch_settings` of them have run, then trains the model one step on them, on a warmup and cosine learning-rate
  schedule. Its steps' number follows Chinchilla's rule: the model's parameters x `tokens_per_parameter`, a setting its
  row's tokens. Every setting is used for one step only. GRPO then teaches it to fill knobs in with fast values: each
  step makes groups of `grpo_group_settings` settings, each group one data set setting with some of its knobs hidden,
  which the model fills in once for each setting of the group; the settings are timed, and a setting faster than its
  group's mean has its choices made likelier, a slower one less likely. A setting's reward is its TFLOP/s over the FP8
  peak, and its advantage is the reward less the group's mean, not divided by the group's spread, since one-run timings
  that run alike would turn their noise into full-size pushes. Its steps' number is `grpo_steps`, on a schedule of its
  own up to `grpo_learning_rate`.
- The model fills knobs in one at a time: at each pass it writes the hidden knob whose likeliest value it is surest of,
  so a knob that depends on another (`in_flight` is at most `stages` - 1) is written once the other is. GRPO samples
  each value from the model's chances; the validation takes the likeliest. GRPO trains each choice on the row as it
  stood when the model made it: one row for each choice, the knob it chose and those it filled after it still hidden.
- The validation measures the model at `validation_shape_count` shapes the model never trains on, every
  `validation_every` steps of either stage and once more at the end: the model fills in every knob but the sizes for
  each shape, and the settings are timed. It prints how close to the FP8 peak they come, their mean, and nothing else:
  the best setting of a shape is unknown without timing them all. The data set holds only the sizes
  `data_set_config.json` lists, so the tuner picks each of m, n and k at random from outside its list: a multiple of
  `size_multiple` between the list's smallest and largest. A size with one listed value keeps it. No shape is written
  down for validation, and the data set leaves no listed shape out.
- m, n and k have one token id each in `dictionary.json`, whatever their size. The size goes in normalized,
  (log2(size) - `size_log2_mean`) / `size_log2_spread`, times the knob's learned row of `value_weight`, added to its
  table row (`token_embedding.cuh`). Every shape trains the same two rows, so a size never trained on still lands
  between the sizes beside it. A learned row for each size would leave it random.
- Every token in `dictionary.json` goes into the model's rows. A token no row can hold, or that holds the same value in
  every row (`constant_memory_bytes`, which CUDA 12.8's ptxas no longer reports), is deleted. A kernel in the configs
  counts, with its knobs' values, though it is not tuned yet: its rows hold them once it is.
- No token is shown or hidden for good. The kernel and m, n and k are always shown; any other knob, and any field, can
  be hidden. The pretraining draws two chances for each row, each from 0 to 1: one hides each of its other knobs, the
  other each of its fields, so the model learns to fill a knob in from whatever the row still shows. GRPO and the
  validation hide every field, since their settings have not run. Only a hidden knob has a loss; the model never fills
  in a field.
- `docs/dictionary_tokens.md` explains every token of `dictionary.json`: what it means, where its value comes from,
  and when it is hidden. A change to a token, or to how its value is made, changes it in the same commit.
- A row is the kernel's token, the knobs' tokens, then one token for each field `dictionary.json` names: the categories
  and numbers known before a run, then those known only after one (`Tokenizer.h`). Every knob but the sizes, every
  category and every number has a hidden token of its own, whose id says which one it is and nothing of its value; a
  hidden knob or field, and a field with no value, goes in as it. A number needs one too, since a shown number goes in
  as its distance from its mean, and 0 would also mean exactly the mean. A shown knob or category goes in as its value's
  token id. A shown number goes in as its token id with (log2(1 + number) - mean) / spread, its mean and spread over
  the first pretraining batch, saved in the model's `config.json`; a number that never moves keeps spread 1.
- The category head has a row for each value of each knob, and at a hidden knob the softmax runs over its own knob's
  values only. The loss is one number with one backward: each hidden knob's cross entropy, times its scale. In the
  pretraining every hidden knob of the batch counts the same; in GRPO a choice's scale is its setting's advantage over
  the step's settings, so a choice in a slow setting is pushed down.
- Every timing is taken with the GPU's SM clock left free, as the GPU runs in use: the clock moves with power and heat,
  and a setting's time moves a little with it; that noise is accepted. TFLOP/s compare with the FP8 peak at the GPU's
  top SM clock. A training setting, in either stage, is timed with one run (`train_warmup_run_count`,
  `train_timed_run_count`), and a validation setting with several, since it is the model's only setting for its shape;
  the worker runs each copy once untimed before its first setting, so no time counts the copy's loading. A setting with
  a run longer than `max_run_milliseconds` is timed no more: the pretraining skips it, and GRPO rewards it 0.
- A setting whose copy was not built (`run_kernel_once` returns it as `compile_failed`), that crashes the GPU, hangs (no
  answer within `worker_reply_seconds`) or fails to launch is data, not an error: the pretraining trains on it with its
  status and 0 TFLOP/s, and no milliseconds, GRPO rewards it 0, and a copy nvcc could not build never stops the tuning.
  A crash is taken to come from the copy, so the training program remembers each copy that crashed and counts its later
  settings as crashed without running them.
- A knob is never fixed in code: compiled knobs come from the build (`-DKNOB_...`); launched knobs the built program
  reads from the data set's rows, which `data_set_config.json`'s values made, with no command-line arguments.
- `data_set_config.json` holds each value exactly as the kernel takes it, so no code translates it: `blocks` 2 is two
  blocks, and "as many as the GPU runs at once" is the kernel's own `0`, not a stand-in or a multiplier.
- Building and running are separate jobs in separate files: the builder (`kernel_builder.h`) knows nothing about the
  program that runs a kernel, and that program's path belongs to the run side.
- A lookup that several programs need belongs in the header that owns the data (`read_kernel_build_config(name)` in
  `KernelBuildConfig.h`), not in each program.

## Code

- Put the tuner's code in `namespace tuner`.
- Every header includes everything it uses and compiles on its own (SF.11). No header relies on what was included
  before it.
- Headers that need nvcc (they launch kernels) end in `.cuh`; plain C++ headers end in `.h`.
- A program is cut into phases, each a function named for its phase (`init_kernel_input`, then `run_kernel_once`, which
  runs the kernel once and returns how long it took on the GPU). `run()` calls them in order and prints; each phase
  returns what it made as one struct (`KernelInput`), named for what it is to the next phase.
- The init phase makes the kernel's entry, once, at the largest sizes: anything that takes GPU memory is made there,
  never inside a run the timing counts. The run phase times exactly what nanochat's model calls on main, nothing more
  and nothing less: where the model's inputs come in 8 bits (`attention_output_8bit_rounded`), the entry structure
  rounds them once when it is made and the entry function times only the product; where the model's call also rounds
  (`mlp_up_8bit_gelu_8bit`, which writes its output in 8 bits), the entry function does that rounding too.
- Order inside a file: the constants, then a list of the functions' declarations, then the main function, then the
  helpers it calls, in the order of the list. In a program, `main` comes before the functions it calls.
- No path, JSON key, JSON value or name written as a literal inside a function body: each is a `constexpr` constant at
  the top of the file (`size_key`, `compiled_text`, `built_kernel_name`). JSON keys end in `_key` and JSON values in
  `_text`. Format strings for printing stay where they are used.
- A value that could change (a version, a GPU architecture, a level) is a constant of its own, never buried in a
  longer string: `cpp_standard = "c++17"` and `gpu_architecture = "90a"`, and a function builds the flags from them.
  A tool's own spellings are constants too (`define_flag = "-D"`, `real_architecture_prefix = "code=sm_"`); only
  punctuation (a space, a comma, `=`, quotes) is written where the string is built.
- A file path is a parameter with a default (`path = default_kernels_build_config_path`): callers pass a path only to
  use another file.
- Constants are `constexpr`, not `#define` (ES.45, Enum.1). Keep `#define` for include guards and for values a
  kernel file must read as a macro.
- Use `enum class` (Enum.3) with lower-case enumerators (Enum.5).
- One structure per thing the code reads, and plain numbers sit in it directly rather than in a structure of their own.
  No nested classes or enums: a part of a structure is a structure of its own in its own file (`Knob` in `Knob.h`, used
  by `KernelBuildConfig`). Every enum class sits in one file, `structures/Enums.h`. A kind of a structure inherits from
  it (`CompiledKnob : public Knob`), and a structure's name is singular: it holds one thing (`CompiledKnob`, not
  `CompiledKnobs`).
- Every structure lives in `tuner/structures/`, in the folder of the part that uses it, one file each, named for it: the
  class and its file have the same name, letter for letter (`Product8bitKernelInput` in `Product8bitKernelInput.cuh`,
  `CompiledKnob` in `CompiledKnob.h`). It is a class with private fields ending in `_` and a `get_`/`set_` pair for each
  field (`get_name()`, `set_name(...)`); a table also gets one entry (`get_row(token_id)`, `set_row(...)`), and a list
  that grows one item at a time an `add_`, so it is not copied out and back to add one. Code uses only these, never a
  field. This is chosen over C.131 ("Avoid trivial getters and setters"). Getters and setters get no comment: what the
  field holds is said once, beside the private field. The private fields come first in the class, then the public
  getters and setters.
- Fill a structure field by field with its setters and named variables (`knob.set_values(...)`), not by position in
  braces. No structured bindings (`auto [a, b]`): read each part into a variable with its own name.
- Return several values as a named struct, never `std::tuple` or `std::pair` with unnamed meaning (F.21).
- No `bool` parameter that switches a function between two jobs: write two functions.
- Make variables and member functions `const` when they do not change (Con.1, Con.2).
- A short statement stays on one line: do not break it in two only to stay under a line length.
- A function's parameters are always on one line, however long, in its declaration and its definition alike.
- No call inside another call: not as an argument (`set_command(build_command(...))`), not in a range-for
  (`for (... : knob.get_values())`), not chained with an index. Read each result into a named variable first
  (`const std::string command = build_command(...);`, then `set_command(command);`).
- Keep deciding and printing apart: a function that works something out returns a struct, and a separate function
  prints it.
- Keep functions short; one function does one thing (F.2, F.3).
- Write the way that reads most simply, even when another is shorter or faster: a loop that builds the result one
  step at a time beats a clever counter with carries and flags.
- Each of a model's tensors has GPU memory of its own. No flat list of all the parameters or gradients with views into
  it: AdamW and the gradient norm go over the tensors one at a time (`AdamW8bitState`).
- When code is deleted, everything that only it used goes with it in the same change: helper functions, types,
  `#include`s, parameters that carried its values, and the comments that describe them. Nothing is left unused.

## Errors

- Report errors by throwing `tuner::Error` from `tuner/structures/Error.h` (E.2).
- Every message lives in `Error.h`'s `error_message` namespace and is general (`cannot_open`, `unknown_value`,
  `not_found`). What is specific to this case (a path, a key, a value) is passed as details after it:
  `Error(error_message::not_found, name, path)` prints `not found: mlp_side, tuner/kernels_build_config.json`.
- `main` has one `catch (const std::exception&)`, which catches `tuner::Error` and library errors alike, reads the
  message into a variable (`const char* message = error.what();`), makes `const Error tuner_error(message);`, calls
  `tuner_error.print()` and returns `EXIT_FAILURE`.

## Names

- Use the name the field already uses for the idea; search for it when unsure. A tunable parameter is a **knob**
  (AutoTVM); a matrix product's sizes are **m, n, k** (BLAS, CUTLASS); the
  model's token count is **vocab_size**, the numbers in each token's row **embedding_dim**, and the mean of its
  squared errors in training its **loss**.
- A file's name says what it works on as well as its role: `kernel_builder.h`, `kernels_build_config.json`, not a bare
  `builder.h`.
- A name says whether it holds one thing or many: `read_kernel_build_config` returns one kernel,
  `read_kernels_build_config` returns the list.
- Types are `PascalCase` (`KernelBuildConfig`, `CostModelParameters`). Functions and variables are `snake_case`. Private
  members end in `_`.
- A class is a noun phrase for what it holds, its main noun last, and a type is never used for something it is not:
  the gradients are `CostModelParameters`, as the parameters are, not a `CostModel`. A structure that holds an
  optimizer's or a training's state ends in `State` (`CostModelAdamWState`, `CostModelTrainState`), and no name ends
  in a vague `Object` (`KernelObjectFile`, the object file nvcc wrote). Names say `train`, not `training`
  (`TrainBatch`, `TrainStepResult`, `train_kernel_settings`).
- Name a value by what it holds, in whole English words: `settings`, `milliseconds`, `kernel_index`. No type labels
  such as `_val`, `_list`, `_map` or `_ptr` (NL.5). A variable that still holds raw JSON ends in `_json`
  (`knob_json`), to tell it from the struct it becomes.
- A name says whose it is and what kind it is, not only what: `knob_values` and `value_index`, not a bare `values` or
  `position`.
- A variable that holds a structure carries the structure's whole name, in snake_case, with what is particular to it
  around it: `train_kernel_settings` and `predicted_kernel_setting` for `KernelSetting`, `best_kernel_run_result` for
  `KernelRunResult`; not `predicted_setting` or `best_result`.
- A name says what the value is to the code that uses it, and stays short: the settings the program times and then
  trains on are `train_kernel_settings`, not `kernel_settings_to_time` or `new_training_kernel_settings`.
- Ask before renaming anything the user has not named.
- No prefix that names who uses the code (`tuner_`, `TUNER_`): a kernel, its file and its constants are named for
  what they do.
- GPU memory that calls share and use only while they run is a **workspace** (cuBLAS, CUTLASS, llm.c), not scratch:
  `CostModelWorkspace`.
- Put the unit in the name when there is one: `peak_milliseconds`, `peak_fp8_tflops`, `l2_megabytes`.
- Booleans read as a question: `is_too_slow`, `has_token`, `failed`.
- A function's name starts with a verb that says what it does: `make_object_file_name`, not `object_name`; a function
  that works out values and stores them is `set_speed`, not `read_speed`.

## Comments

- Write plain, complete English sentences. Say things the way you would explain them to a colleague, not in
  shorthand.
- Say only what stays true: the tuner's code works for any kernel, so its comments do not say "8-bit" or name today's
  kernels unless the code itself is tied to them.
- Each file starts with a short paragraph: what the file is for and what it holds. Files that move tensors add a table
  of each tensor's type and shape.
- A file cut into parts marks each part with a heading in the LLVM style: the title, in sentence case, between two
  lines of `//===---...---===//`, each 80 characters long, as the run files and the entries do. No other kind of
  heading or separator, such as lines of `─`, `═` or `/`.

  ```cpp
  //===----------------------------------------------------------------------===//
  // Particular to this kernel
  //===----------------------------------------------------------------------===//
  ```
- Above a function, `///` says what it does in one or two sentences, then lists its parameters:

  ```cpp
  /// Returns the kernel with this name from kernels_build_config.json.
  ///
  ///   name   the kernel's name, such as "qkv_8bit_baseline"
  ///   path   the kernels_build_config.json to read; default_kernels_build_config_path when not given
  ```

- How a function works goes in `//` comments inside its body, next to the code it explains.
- Explain why, not what: do not repeat in words what the code already says.
- No examples in comments ("such as {1, 2}"); add one only where asked.
- Never write these rules, or anything said in review, into the code as a comment: a comment explains the code, not
  the instruction it follows ("The functions, the main one first; their code follows in the same order" only repeated
  the rule on the order inside a file).

## Diagrams

- Each main flow has a UML 2.5 activity diagram in `docs/`, written in PlantUML: each program (`make test`, `make data`,
  `make build`, `make train`, `python/cost_model.py`, `python/compare_with_nanochat.py`) and the tuner as a whole. A
  diagram is named for the program it draws, then `_activity_diagram.puml`, and the SVG PlantUML renders from it sits
  beside it under the same name.
- A diagram's name starts with its number, so the files list in the order they are read, as IDEF0 and data flow
  diagrams number theirs. The overview of the whole tuner is level 0 (`0_pipeline_activity_diagram.puml`). Each action
  on it carries a number, in the order the tuner runs, and the diagram that draws that action starts with the same
  number (`3_build_kernel_activity_diagram.puml` draws action 3). A diagram of a step inside diagram 4 adds a part
  for each level down (`4_1_time_kernel_setting_activity_diagram.puml`), and the actions in diagram 4 that run that
  step say so in a note, by its number (`as diagram 4.1 draws it`), rather than drawing it again. The number is also
  the first word of the diagram's title, with dots between its parts (`4.1`).
- A part of a flow that runs from several places in it is an activity of its own, drawn once in a frame named for
  it (`group act Run the kernel once: run_kernel_once { ... }`), and each action that runs it says so in a note.
- A diagram draws the code as it is: a change to a flow changes its diagram in the same commit.
- The notation is UML's. `start` and `stop` mark where the run begins and ends. Each step is one action, named in
  plain words, with the function that does it on a second line in monospace. A decision has a guard in square
  brackets on each way out (`[all]`, `[data_set]`). Steps that run at the same time are a fork and a join (`fork`,
  `fork again`, `end fork`), never a partition: a partition says who does the steps, not that they run together. Data
  passed from one step to the next is an object node, a plain box (`:compiled_combinations; <<object>>`), and the
  files a step reads or writes go in a note beside it.
- A diagram's file starts with a `'` comment that says what it draws and how to render it.

## Help file

- Every function written here, and every program, has a page in the help file, `docs/ATFormer.chm`, a Windows
  Compiled HTML Help file. Its project in `docs/chm/` is laid out as HTML Help projects are, as Sandcastle builds
  them: the project, contents and index files at its root, the pages in `html/` as `.htm` files, written by hand, and
  the stylesheet in `styles/`. In `html/`: `index.htm` the start page and `programs.htm` the list of programs;
  `functions/` one page for each function, named for it (`write_kernel_settings.htm`), a member function's for its
  class, a dot and the function (`KernelSetting.make_shape.htm`), and overloads on one page; `programs/` one for each
  program; `files/` the repository's folders as they are, an `index.htm` in each, a table of what the folder holds, and
  a page for each source file, named for it (`files/tuner/data_set.h.htm`), its header paragraph and a table of its
  functions. Getters and setters have none, nor do the kernels in `target/`, which are main's.
- A function's page has, in this order: its name, what it does in a few words and the file it is in; Synopsis, the
  `#include` it needs, or the program file it sits in, and its declaration; Description, what it does, then a table of
  each parameter's meaning; Return value; Errors, a table of each error it throws, or a list of each case that stops
  the program, when it has one; See also, a table of the functions it calls, those that call it and the programs whose
  `main` calls it, each with what it does. A program's page has Synopsis, Description, Options when it takes any, Exit
  status, Files and See also.
- `ATFormer.hhc` is the contents tree, the folders, files and functions as the repository lays them out;
  `ATFormer.hhk` the index, every function by its name and a member function also by its own; `ATFormer.hhp` the
  project, which lists every page.
- A page tells the code as it is: a change to a function or a program changes its page, the tree and the index in the
  same commit, and `make chm` compiles `docs/ATFormer.chm` again, committed with them.

## Commits

- A commit message follows Git's own guidance (`git commit`'s DISCUSSION) and the seven rules of
  [How to Write a Git Commit Message](https://cbea.ms/git-commit/): a subject line that sums up the change in 50
  characters or fewer (72 at most), capitalized, with no full stop, in the imperative mood ("Time the baseline kernels
  through an entry", which reads "If applied, this commit will time the baseline kernels through an entry"); then a
  blank line; then a body wrapped at 72 characters that says what changed and why, not how. No type prefix (`feat:`).
- Commits are written by the user alone: no `Co-Authored-By` line.
- One commit holds one logical change, which can be judged on its own, and the code builds after each one, as git's
  SubmittingPatches and the Linux kernel's submitting-patches ask: work that holds several changes goes in as several
  commits, in an order where each builds on the last. A message that needs to list several changes is a sign the
  commit should be split.
- The body says what the change does and why: the problem it solves and why the result is better. It never repeats
  CLAUDE.md or says which rules the change follows.
