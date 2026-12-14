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
// The token id of each kernel, each knob's value and each category.
constexpr const char* default_dictionary_path = "configs/dictionary.json";
// Where each kernel's settings files go: its data set and its tokens.
constexpr const char* default_data_set_folder = "data";
// Where the build writes each kernel's object files, logs and program, one folder for each kernel inside.
constexpr const char* default_build_folder = "build";
// The name of the copy file the build writes into the kernel's folder: it adds one built copy of the kernel.
constexpr const char* copy_source_file_name = "kernel_copy.cu";
// The file with the main of the program that tunes the kernel.
constexpr const char* tune_main_path = "tools/train_cost_model.cu";
// Where the run files are, and the end of a run file's name, which follows the kernel's name. The build puts the
// kernel's run file in front of the copy file and of the tuning program.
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
// A batch: this many settings that ran, the data set's next rows, timed just before the step that trains on them. The
// 8-bit products take rows in multiples of 16, so this must be one too.
constexpr std::size_t batch_settings = 256;
// The random generator's start for picking the validation shape, so every run measures its loss at the same shape.
constexpr unsigned validation_seed = 5;
// Every size in data_set_config.json is a multiple of this. A validation size is one too, so the kernels take it the
// way they take the listed ones.
constexpr int size_multiple = 64;
// Training steps between two measures of the model's loss on the validation batch.
constexpr int validation_every = 100;
// What the validation settings are, in the error when too few of them run.
constexpr const char* validation_batch_name = "validation batch";
// Chinchilla's rule (Hoffmann et al., 2022): a model trains best on about this many tokens for each of its parameters.
// The training's steps come from it and the model's size.
constexpr std::size_t tokens_per_parameter = 20;
// The learning rate's schedule: a straight line up to adamw_learning_rate over the first warmup_steps steps, then half
// a cosine down to min_learning_rate at the last step.
constexpr int warmup_steps = 200;
constexpr float min_learning_rate = 0.0f;

//===----------------------------------------------------------------------===//
// Timing a setting
//===----------------------------------------------------------------------===//

// The seed of a kernel's random inputs, so every run times the kernel on the same values.
constexpr std::uint64_t input_seed = 0;
// Runs before the timed ones and not counted, so the first launch's extra cost is left out.
constexpr int warmup_run_count = 3;
// Runs whose times are kept; the setting's time is their mean.
constexpr int timed_run_count = 10;
// A setting whose warmup run takes longer than this is skipped: timed no more and not trained on. A few settings, such
// as a product on one or two blocks, run hundreds of times slower than the rest; timing each of them every run would
// take most of the training's time, and they are never the fastest.
constexpr double max_run_milliseconds = 20.0;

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
constexpr const char* model_score_key = "score";
constexpr const char* model_peak_fp8_tflops_key = "peak_fp8_tflops";
// What the model's score is, in words, for whoever reads config.json.
constexpr const char* score_formula_text = "ln(tflops / peak_fp8_tflops)";

//===----------------------------------------------------------------------===//
// The GPU
//===----------------------------------------------------------------------===//

// What an H100 SM's tensor cores do in one clock in FP8 (E4M3), without sparsity: 4 tensor cores, each 1,024
// multiply-adds, each 2 operations. The peak every timed setting is compared with is this x the SMs x the GPU's top
// SM clock.
constexpr double fp8_operations_per_sm_per_clock = 8192.0;

//===----------------------------------------------------------------------===//
// The JSON files' keys and words, and the knobs' names
//===----------------------------------------------------------------------===//

// The keys kernels_build_config.json and data_set_config.json use for a kernel's knobs, and a knob's run type and
// values.
constexpr const char* knobs_key = "knobs";
constexpr const char* run_type_key = "run_type";
constexpr const char* values_key = "values";
// The keys kernels_build_config.json uses for what a kernel runs: the kernel's file, its entry function, which the
// tuner times, and the entry structure that function runs on.
constexpr const char* file_key = "file";
constexpr const char* function_key = "function";
constexpr const char* entry_key = "entry";
// The two words kernels_build_config.json writes for a knob's run_type.
constexpr const char* compiled_text = "compiled";
constexpr const char* launched_text = "launched";
// The keys of the parts of dictionary.json that hold token ids.
constexpr const char* dictionary_kernel_key = "kernel";
constexpr const char* dictionary_knobs_key = "knobs";
constexpr const char* dictionary_categories_key = "categories";
// The size knobs' names, as kernels_build_config.json and the settings files write them: together they are a setting's
// shape.
constexpr const char* m_knob_name = "m";
constexpr const char* n_knob_name = "n";
constexpr const char* k_knob_name = "k";

}  // namespace tuner

#endif  // TUNER_CONFIG_H
