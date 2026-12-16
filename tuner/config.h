// config.h: every setting the tuner's code uses, in one place: the paths, the kernel to build, how nvcc builds it,
// how the data set is made, how the model trains, and the keys and words of the JSON files.
//
// Each path starts from the repository's root, where the programs run.
#ifndef TUNER_CONFIG_H
#define TUNER_CONFIG_H

#include <cstddef>
#include <cstdint>

#include "structures/Enums.h"

namespace tuner {

//===----------------------------------------------------------------------===//
// Paths
//===----------------------------------------------------------------------===//

// The kernels the tuner knows: each one's knobs, and whether each knob is compiled or launched.
constexpr const char* default_kernels_build_config_path = "configs/kernels_build_config.json";
// Each knob's values, which the builder builds and the data set is made from.
constexpr const char* default_data_set_config_path = "configs/data_set_config.json";
// The token id of each kernel, each knob's value, each category's value and each number, each marked as an input the
// model reads or a hidden field it predicts.
constexpr const char* default_dictionary_path = "configs/dictionary.json";
// The Nsight Compute metric each profiled number is read from.
constexpr const char* default_profile_config_path = "configs/profile_config.json";
// Where each kernel's settings files go: its data set and its tokens.
constexpr const char* default_data_set_folder = "data";
// Where the build writes each kernel's object files, logs and program, one folder for each kernel inside.
constexpr const char* default_build_folder = "build";
// The name of the copy file the build writes into the kernel's folder: it adds one built copy of the kernel.
constexpr const char* copy_source_file_name = "kernel_copy.cu";
// The file with the main of the program that times the kernel's settings, which the build links with the copies.
constexpr const char* timing_main_path = "tools/time_kernel_settings.cu";
// Where the run files are, and the end of a run file's name, which follows the kernel's name. The build puts the
// kernel's run file in front of the copy file and of the timing program.
constexpr const char* kernel_runs_folder = "tuner/kernel_runs";
constexpr const char* run_file_suffix = "_run.cuh";

//===----------------------------------------------------------------------===//
// The kernel to build
//===----------------------------------------------------------------------===//

// The kernel to build, as kernels_build_config.json names it.
constexpr const char* built_kernel_name = "attention_output_8bit_baseline";

//===----------------------------------------------------------------------===//
// The build
//===----------------------------------------------------------------------===//

// Which copies the builder builds. all: one for every combination of the compiled knobs' values, so the program runs
// any data set and a new data set needs no new build. data_set: one for each combination the data set's settings use,
// fewer and so faster to build, but a new data set needs a new build.
constexpr BuildMode build_mode = BuildMode::all;
// The compiler, and the values its flags carry: optimized, C++17, for the H100 (sm_90a, which WGMMA and TMA need).
constexpr const char* nvcc_path = "nvcc";
constexpr const char* optimization_level = "3";
constexpr const char* cpp_standard = "c++17";
constexpr const char* gpu_architecture = "90a";
// nvcc's own spellings of its flags.
constexpr const char* optimization_flag = "-O";
constexpr const char* standard_flag = "-std=";
constexpr const char* gencode_flag = "-gencode";
constexpr const char* virtual_architecture_prefix = "arch=compute_";
constexpr const char* real_architecture_prefix = "code=sm_";
constexpr const char* define_flag = "-D";
constexpr const char* output_flag = "-o";
// Compile only, into an object file: the copy has no main of its own.
constexpr const char* compile_only_flag = "-c";
// nvcc reads more of its command from this file: the kernel's flags, and the link's object files, too many for one
// command.
constexpr const char* options_file_flag = "--options-file";
// nvcc reads this file in front of the source: the kernel's file and its run file put in front of the copy file.
constexpr const char* pre_include_flag = "-include";
// nvcc hands ptxas the flag after this one; ptxas's -v prints each function's registers, spills, stack and shared
// memory into the copy's log, where the training program reads them as the copy's compile numbers.
constexpr const char* ptxas_options_flag = "-Xptxas";
constexpr const char* ptxas_verbose_flag = "-v";
// The timing program reads the GPU's clocks, power and temperature through NVML. The link takes NVML's stub from the
// CUDA toolkit; the driver's own library takes its place when the program runs.
constexpr const char* library_folder_flag = "-L";
constexpr const char* library_flag = "-l";
constexpr const char* nvml_library_folder = "/usr/local/cuda/lib64/stubs";
constexpr const char* nvml_library_name = "nvidia-ml";
// The start of the macro each compiled knob is passed as.
constexpr const char* knob_macro_prefix = "KNOB_";
// The macros that pass the run file the names kernels_build_config.json gives: the kernel's entry function, which it
// times, and the entry structure that function runs on.
constexpr const char* kernel_function_macro = "KERNEL_FUNCTION";
constexpr const char* kernel_entry_macro = "KERNEL_ENTRY";
constexpr const char* object_extension = ".o";
// Each copy's log beside its object file: everything nvcc prints while building it, kept so a failed build can be
// looked into.
constexpr const char* log_extension = ".log";
// The shell's own spellings: send what a command prints to a file, and its errors to the same place.
constexpr const char* output_redirect = ">";
constexpr const char* errors_to_output_redirect = "2>&1";
// The file in the kernel's folder that lists its object files for the link.
constexpr const char* object_list_file_name = "objects.txt";
// The file in the kernel's folder that holds the flags that say which kernel it is, for every build and the link.
constexpr const char* kernel_flags_file_name = "kernel_flags.txt";

//===----------------------------------------------------------------------===//
// The build machine
//===----------------------------------------------------------------------===//

// Where Linux tells what the CPU is and how much memory the machine has, and the keys of the lines the builder reads
// there.
constexpr const char* cpu_info_path = "/proc/cpuinfo";
constexpr const char* memory_info_path = "/proc/meminfo";
constexpr const char* cpu_model_key = "model name";
constexpr const char* cpu_package_key = "physical id";
constexpr const char* cpu_core_key = "core id";
constexpr const char* memory_total_key = "MemTotal";
constexpr const char* memory_available_key = "MemAvailable";
// The bytes in one of /proc/meminfo's kilobytes, which are 1,024 bytes, and in a gigabyte.
constexpr double bytes_per_memory_info_kilobyte = 1024.0;
constexpr double bytes_per_gigabyte = 1e9;
// nvcc's flag that prints its version, the word in front of the version in what it prints, and the shell's
// spelling for leaving out a command's errors.
constexpr const char* version_flag = "--version";
constexpr const char* nvcc_release_word = "release ";
constexpr const char* errors_discarded_redirect = "2>/dev/null";

//===----------------------------------------------------------------------===//
// The data set
//===----------------------------------------------------------------------===//

// The end of a settings file's name, after the kernel's name.
constexpr const char* kernel_settings_extension = ".csv";
// How many settings the data set holds, each a different combination of the knobs' values, each knob's value picked by
// its probability. With build_mode data_set, the builder builds one copy for each group of them with the same compiled
// knobs' values, so this also bounds the build.
constexpr std::size_t data_set_settings = 3000;

//===----------------------------------------------------------------------===//
// The model
//===----------------------------------------------------------------------===//

// How many numbers each token's row holds. The 8-bit attention takes heads of exactly 128 numbers, and a row is its
// heads side by side, so this is a whole number of 128s: 128 is one head.
constexpr std::size_t embedding_dim = 128;
// How many transformer blocks the tokens pass through, one after another.
constexpr std::size_t block_count = 3;
// A size goes into the model normalized: (log2(size) - size_log2_mean) / size_log2_spread. log2, so doubling a size
// moves it the same step whatever the size; the mean and the spread bring the kernels' sizes, 512 to about 20,000, to
// about -1.5 to 1.2, near 0, where a learned row times the value neither vanishes nor swamps the knob's own row.
constexpr float size_log2_mean = 12.0f;
constexpr float size_log2_spread = 2.0f;
// The spread of the random numbers the parameters start with: small, so no token outweighs the others before training.
constexpr float init_std = 0.02f;
// The random generator's start for the cost model's first parameters, so the same model is made every time.
constexpr unsigned cost_model_seed = 2;

//===----------------------------------------------------------------------===//
// The cost model's training
//===----------------------------------------------------------------------===//

// AdamW's settings. The learning rate is how far a step moves the parameters, here its peak, which the schedule below
// rises to; beta1 and beta2 are how much of the old first and second moments each step keeps; eps keeps its division
// from dividing by 0; weight decay pulls the decayed parameters a little toward 0 each step.
constexpr float adamw_learning_rate = 1e-3f;
constexpr float adamw_beta1 = 0.9f;
constexpr float adamw_beta2 = 0.95f;
constexpr float adamw_eps = 1e-8f;
constexpr float adamw_weight_decay = 0.01f;
// The norm all the gradients together are clipped to before a step, so one large gradient cannot throw the model off.
constexpr float max_gradient_norm = 1.0f;
// A batch: this many settings, timed just before the step that trains on them: in the pretraining, the data set's next
// rows that ran; in GRPO, the settings the model filled in. The 8-bit products take rows in multiples of 16, so this
// must be one too.
constexpr std::size_t batch_settings = 256;
// The random generator's start for the training's random choices: which knobs and fields each pretraining row hides,
// which knobs each GRPO group hides, and the values the model's sampling writes. A fixed start makes every run choose
// the same.
constexpr unsigned train_seed = 7;
// The random generator's start for picking the validation shapes, so every run measures the model at the same shapes.
constexpr unsigned validation_seed = 5;
// How many shapes the validation measures the model at, each one the model never trains on.
constexpr std::size_t validation_shape_count = 10;
// Every size in data_set_config.json is a multiple of this. A validation size is one too, so the kernels take it the
// way they take the listed ones.
constexpr int size_multiple = 64;
// Steps, of either stage, between two validations.
constexpr int validation_every = 100;
// Chinchilla's rule (Hoffmann et al., 2022): a model trains best on about this many tokens for each of its parameters.
// The pretraining's steps come from it and the model's size.
constexpr std::size_t tokens_per_parameter = 20;
// The pretraining's learning rate: a straight line up to adamw_learning_rate over the first warmup_steps steps, then
// half a cosine down to min_learning_rate at its last step.
constexpr int warmup_steps = 200;
constexpr float min_learning_rate = 0.0f;
// The second stage, GRPO (Shao et al., 2024): each group is one data set setting with some of its knobs hidden, which
// the model fills in grpo_group_settings times; the group's settings are timed and compared, so batch_settings must be
// a multiple of grpo_group_settings. Its learning rate follows the same shape as the pretraining's, over grpo_steps
// steps, up to grpo_learning_rate: smaller, so the rewards' noise does not undo what the pretraining taught.
constexpr int grpo_steps = 300;
constexpr std::size_t grpo_group_settings = 4;
constexpr int grpo_warmup_steps = 20;
constexpr float grpo_learning_rate = 1e-4f;

//===----------------------------------------------------------------------===//
// Timing a setting
//===----------------------------------------------------------------------===//

// The seed of a kernel's random inputs, so every run times the kernel on the same values.
constexpr std::uint64_t input_seed = 0;
// How each training setting is timed, in both stages: one run, its time kept as it is. The run is noisier than a mean
// of several, but timing is nearly all of a training step's time, and a million settings average the noise out. A
// copy's first launch in a timing worker loads its code onto the GPU, so the worker runs each copy once untimed before
// its first setting.
constexpr int train_warmup_run_count = 0;
constexpr int train_timed_run_count = 1;
// How each validation setting is timed: runs not counted, then runs whose mean is the setting's time. The validation
// has only one setting for each shape, and its speed is what the model is judged by, so it is timed with care.
constexpr int validation_warmup_run_count = 3;
constexpr int validation_timed_run_count = 10;
// A setting with a run longer than this is skipped: timed no more and not trained on. A few settings, such as a product
// on one or two blocks, run hundreds of times slower than the rest; timing each of them every run would take most of
// the training's time, and they are never the fastest.
constexpr double max_run_milliseconds = 20.0;
// How each setting that ran is profiled: one run, under Nsight Compute, after it is timed.
constexpr int profile_warmup_run_count = 0;
constexpr int profile_timed_run_count = 1;

//===----------------------------------------------------------------------===//
// The timing worker
//===----------------------------------------------------------------------===//

// The training program times settings through a worker, the timing program run as a process of its own: a setting
// that crashes the GPU breaks the CUDA context of the process that ran it, and then only the worker is lost. How long
// the training program waits for a new worker to make its inputs and say it is ready, and for the answer to one
// setting, before it takes the worker as stuck, stops it and starts a new one.
constexpr int worker_start_seconds = 120;
constexpr int worker_reply_seconds = 10;
// The line a worker sends once its inputs are made and it can take settings.
constexpr const char* worker_ready_text = "ready";
// The exit code a worker ends with on an error of the tuner's own, such as a knob no kernel has. A crash ends it any
// other way, so the training program stops on this one rather than count the setting as crashed.
constexpr int worker_error_exit_code = 2;
// How long the training program waits for the profile worker's answer to one setting: Nsight Compute runs the kernel
// once for each pass its metrics need, so a setting takes far longer than its timing does.
constexpr int profile_reply_seconds = 120;
// The words a worker's answer starts with, for how the setting's run ended: dictionary.json's status names, and
// too_slow, which skips the setting, so it is no token.
constexpr const char* ran_text = "ran";
constexpr const char* compile_failed_text = "compile_failed";
constexpr const char* launch_failed_text = "launch_failed";
constexpr const char* too_slow_text = "too_slow";
constexpr const char* crashed_text = "crashed";
// The word a worker's answer gives for a number it does not have, such as the GPU's state after a run that failed.
constexpr const char* missing_number_text = "none";

//===----------------------------------------------------------------------===//
// The profile worker
//===----------------------------------------------------------------------===//

// The profile worker is Nsight Compute's command line, ncu, running the timing program: it profiles each kernel the
// timing program runs between cudaProfilerStart and cudaProfilerStop, with the clocks left free as in the timing, and
// writes each kernel's metrics as one line of CSV, in base units, into the kernel's folder.
constexpr const char* ncu_path = "ncu";
constexpr const char* ncu_metrics_flag = "--metrics";
constexpr const char* ncu_csv_flag = "--csv";
constexpr const char* ncu_page_flag = "--page";
constexpr const char* ncu_raw_page_text = "raw";
constexpr const char* ncu_units_flag = "--print-units";
constexpr const char* ncu_base_units_text = "base";
constexpr const char* ncu_profile_from_start_flag = "--profile-from-start";
constexpr const char* ncu_off_text = "off";
constexpr const char* ncu_clock_control_flag = "--clock-control";
constexpr const char* ncu_clock_control_none_text = "none";
constexpr const char* ncu_log_file_flag = "--log-file";
constexpr const char* profile_log_file_name = "profile.csv";
// The CSV's columns that say which kernel a line is.
constexpr const char* profile_id_column_text = "ID";
constexpr const char* profile_kernel_name_column_text = "Kernel Name";
// The empty kernel the timing program runs before each profiled setting, so the CSV's lines can be told apart by
// setting: every kernel after one marker and before the next is the setting's.
constexpr const char* setting_marker_kernel_name = "mark_setting_kernel";
// profile_config.json's keys: the numbers read from a metric, or from several added up; the metric of each resource's
// limit on the blocks an SM runs at once, by its occupancy_limit name; and the metric of a kernel's time, which picks
// the setting's longest kernel as the one its numbers come from.
constexpr const char* profile_numbers_key = "numbers";
constexpr const char* profile_occupancy_limits_key = "occupancy_limits";
constexpr const char* profile_duration_key = "duration";

//===----------------------------------------------------------------------===//
// The GPU's state
//===----------------------------------------------------------------------===//

// dictionary.json's names for why the GPU held its clocks back, the worst first, as the timing program reads them from
// NVML after each run.
constexpr const char* throttle_hardware_power_brake_text = "hardware_power_brake";
constexpr const char* throttle_hardware_thermal_text = "hardware_thermal";
constexpr const char* throttle_hardware_slowdown_text = "hardware_slowdown";
constexpr const char* throttle_software_thermal_text = "software_thermal";
constexpr const char* throttle_software_power_cap_text = "software_power_cap";
constexpr const char* throttle_sync_boost_text = "sync_boost";
constexpr const char* throttle_applications_clocks_text = "applications_clocks";
constexpr const char* throttle_idle_text = "idle";
constexpr const char* throttle_none_text = "none";

//===----------------------------------------------------------------------===//
// The tuning
//===----------------------------------------------------------------------===//

// Training steps between two lines of the training log.
constexpr int print_loss_every = 10;
// Training steps between two saves of the model's parameters; the model is saved once more when the training ends.
constexpr int save_model_every = 500;
// Where the model is saved: a folder for each kernel inside, as Hugging Face keeps a model, with the parameters in one
// safetensors file, the sizes in config.json and the tokenizer's dictionary.json beside them.
constexpr const char* default_model_folder = "models";
constexpr const char* model_file_name = "model.safetensors";
constexpr const char* model_config_file_name = "config.json";
constexpr const char* dictionary_file_name = "dictionary.json";
// The ending of a file a save writes first; it takes its own name only once it is whole.
constexpr const char* unfinished_extension = ".unfinished";
// Spaces each level of config.json is indented by.
constexpr int model_config_indent = 2;

//===----------------------------------------------------------------------===//
// The safetensors format
//===----------------------------------------------------------------------===//

// A safetensors file is an 8-byte little-endian header length, a JSON header naming each tensor's dtype, shape and
// byte range, then the tensors' raw bytes. The header is padded with spaces to a multiple of this, so the bytes after
// it start aligned.
constexpr std::size_t safetensors_alignment = 8;
// The header's keys and words.
constexpr const char* safetensors_metadata_key = "__metadata__";
constexpr const char* safetensors_format_key = "format";
constexpr const char* safetensors_pytorch_text = "pt";
constexpr const char* safetensors_dtype_key = "dtype";
constexpr const char* safetensors_shape_key = "shape";
constexpr const char* safetensors_data_offsets_key = "data_offsets";
// The format's names for the tensors' dtypes.
constexpr const char* safetensors_float32_text = "F32";
constexpr const char* safetensors_float16_text = "F16";
constexpr const char* safetensors_bfloat16_text = "BF16";
constexpr const char* safetensors_int32_text = "I32";
constexpr const char* safetensors_e4m3_text = "F8_E4M3";

//===----------------------------------------------------------------------===//
// The saved model's config.json
//===----------------------------------------------------------------------===//

// Its keys: what a program that loads the model needs to make the same model and feed it the same tokens.
constexpr const char* model_kernel_key = "kernel";
constexpr const char* model_step_key = "step";
constexpr const char* model_knob_names_key = "knob_names";
constexpr const char* model_vocab_size_key = "vocab_size";
constexpr const char* model_embedding_dim_key = "embedding_dim";
constexpr const char* model_block_count_key = "block_count";
constexpr const char* model_head_size_key = "head_size";
constexpr const char* model_layer_norm_epsilon_key = "layer_norm_epsilon";
constexpr const char* model_size_log2_mean_key = "size_log2_mean";
constexpr const char* model_size_log2_spread_key = "size_log2_spread";
constexpr const char* model_row_tokens_key = "row_tokens";
constexpr const char* model_peak_fp8_tflops_key = "peak_fp8_tflops";
// Each number's mean and spread, after log2(1 + number), from the first training batch: a number goes in as
// (log2(1 + number) - mean) / spread.
constexpr const char* model_number_statistics_key = "number_statistics";
constexpr const char* model_mean_key = "mean";
constexpr const char* model_spread_key = "spread";

//===----------------------------------------------------------------------===//
// The GPU
//===----------------------------------------------------------------------===//

// The GPU the tuner runs on, as CUDA counts its GPUs.
constexpr int cuda_device = 0;
// The length of the text CUDA writes a GPU's PCI bus id into, which NVML finds the same GPU by.
constexpr int pci_bus_id_length = 32;
// What an H100 SM's tensor cores do in one clock in FP8 (E4M3), without sparsity: 4 tensor cores, each 1,024
// multiply-adds, each 2 operations. The peak every timed setting is compared with is this x the SMs x the GPU's top
// SM clock.
constexpr double fp8_operations_per_sm_per_clock = 8192.0;
// The operations in a tera-operation, which a TFLOP/s counts in a second.
constexpr double operations_per_teraoperation = 1e12;

//===----------------------------------------------------------------------===//
// The JSON files' keys and words, and the knobs' names
//===----------------------------------------------------------------------===//

// The keys kernels_build_config.json and data_set_config.json use for a kernel's knobs, and a knob's run type and
// values.
constexpr const char* knobs_key = "knobs";
constexpr const char* run_type_key = "run_type";
constexpr const char* values_key = "values";
// The keys kernels_build_config.json uses for what a kernel runs: the kernel's file, its entry function, which the
// tuner times, the entry structure that function runs on, and the GPU function that does the kernel's work, whose
// numbers are read from ptxas's report.
constexpr const char* file_key = "file";
constexpr const char* function_key = "function";
constexpr const char* entry_key = "entry";
constexpr const char* main_kernel_key = "main_kernel";
// The two words kernels_build_config.json writes for a knob's run_type.
constexpr const char* compiled_text = "compiled";
constexpr const char* launched_text = "launched";
// The keys kernels_build_config.json uses for the bytes of each value the kernel reads from its two inputs and of each
// value it writes, from which a setting's least traffic to memory is worked out.
constexpr const char* input_value_bytes_key = "input_value_bytes";
constexpr const char* output_value_bytes_key = "output_value_bytes";
// The keys of the parts of dictionary.json that hold token ids, and of the two sides of its categories and numbers:
// the fields known before a run and those known only after one.
constexpr const char* dictionary_kernel_key = "kernel";
constexpr const char* dictionary_knobs_key = "knobs";
constexpr const char* dictionary_categories_key = "categories";
constexpr const char* dictionary_numbers_key = "numbers";
constexpr const char* dictionary_input_key = "input";
constexpr const char* dictionary_hidden_key = "hidden";
// The name of the token that stands in for a knob, a category or a number whose row does not show its value: one the
// row hides, or one the setting has no value for.
constexpr const char* hidden_value_text = "hidden";
// The key of a number's token that goes in with the number's value.
constexpr const char* number_value_key = "value";
// dictionary.json's categories the tuner fills itself, and roofline_bound's two values.
constexpr const char* status_key = "status";
constexpr const char* throttle_reason_key = "throttle_reason";
constexpr const char* occupancy_limit_key = "occupancy_limit";
constexpr const char* roofline_bound_key = "roofline_bound";
constexpr const char* compute_bound_text = "compute";
constexpr const char* memory_bound_text = "memory";
// dictionary.json's numbers the tuner works out or reads itself; profile_config.json names the rest.
constexpr const char* milliseconds_key = "milliseconds";
constexpr const char* tflops_key = "tflops";
constexpr const char* sm_clock_mhz_key = "sm_clock_mhz";
constexpr const char* memory_clock_mhz_key = "memory_clock_mhz";
constexpr const char* power_watts_key = "power_watts";
constexpr const char* power_cap_watts_key = "power_cap_watts";
constexpr const char* temperature_celsius_key = "temperature_celsius";
constexpr const char* registers_per_thread_key = "registers_per_thread";
constexpr const char* spill_store_bytes_key = "spill_store_bytes";
constexpr const char* spill_load_bytes_key = "spill_load_bytes";
constexpr const char* local_memory_bytes_per_thread_key = "local_memory_bytes_per_thread";
constexpr const char* static_shared_bytes_per_block_key = "static_shared_bytes_per_block";
constexpr const char* blocks_per_sm_key = "blocks_per_sm";
constexpr const char* blocks_at_once_key = "blocks_at_once";
constexpr const char* waves_key = "waves";
constexpr const char* last_wave_full_percent_key = "last_wave_full_percent";
constexpr const char* dynamic_shared_bytes_per_block_key = "dynamic_shared_bytes_per_block";
constexpr const char* flops_key = "flops";
constexpr const char* minimum_bytes_key = "minimum_bytes";
constexpr const char* arithmetic_intensity_key = "arithmetic_intensity";
constexpr const char* shared_bytes_per_block_key = "shared_bytes_per_block";
constexpr const char* sm_count_key = "sm_count";
constexpr const char* l2_megabytes_key = "l2_megabytes";
constexpr const char* peak_sm_clock_mhz_key = "peak_sm_clock_mhz";
constexpr const char* peak_fp8_tflops_key = "peak_fp8_tflops";
constexpr const char* peak_bandwidth_gigabytes_per_second_key = "peak_bandwidth_gigabytes_per_second";
constexpr const char* driver_version_key = "driver_version";
constexpr const char* cuda_version_key = "cuda_version";
// The size knobs' names, as kernels_build_config.json and the settings files write them: together they are a setting's
// shape.
constexpr const char* m_knob_name = "m";
constexpr const char* n_knob_name = "n";
constexpr const char* k_knob_name = "k";

}  // namespace tuner

#endif  // TUNER_CONFIG_H
