// train_cost_model.cu: the program that tunes one kernel on the GPU, and its cost model, a small transformer that
// writes a fast setting for a shape, one knob at a time, with everything that trains it.
//
// It trains the model in two stages, as a language model is first pretrained on text and then taught to answer.
//
// The pretraining teaches the model to fill in knobs. Each step times the data set's next rows, which data_set.h wrote
// in a random order, until batch_settings of them are timed, profiles those that ran, then trains the model one step
// on them. Each row draws two chances, each from 0 to 1: one hides each of its knobs but the sizes at random, the other
// each of its fields, so the model learns to fill a knob in from whatever the row still shows. The loss is the cross
// entropy of the model's choice at each hidden knob. Every setting is used for one step only; the steps' number follows
// Chinchilla's rule.
//
// GRPO then teaches it to fill knobs in with fast values. Each step makes groups of grpo_group_settings settings: a
// group starts from one data set setting picked at random, hides a random share of its knobs and all its fields, and
// the model fills the hidden knobs in, once for each setting of the group, by sampling its choices. The settings are
// timed, and each one's reward is its TFLOP/s over the FP8 peak; a setting faster than its group's mean has its choices
// made more likely, a slower one less. Each choice is trained on the row as it stood when the model made it.
//
// The model fills knobs in one at a time: at each pass it writes the hidden knob whose likeliest value it is surest of,
// so a knob that depends on another, as in_flight does on stages, is written once the other is.
//
// It never runs the tuned kernel itself: a timing worker does, the kernel's timing program
// (time_kernel_settings.cu, linked with every built copy) run as a process of its own, which this program sends each
// setting to and reads its time and the GPU's state back from (timing_worker.h). A setting that crashes the GPU breaks
// the CUDA context of the process that ran it, so only the worker is lost: the setting counts as a failure, and a new
// worker starts. A setting whose copy was not built, or that fails to launch, is a failure too: the pretraining trains
// on it, and GRPO rewards it 0. One that ran too slow is skipped by the pretraining, and rewarded 0 by GRPO.
//
// Once a pretraining batch is timed, a profile worker, the same timing program run under Nsight Compute
// (kernel_profile.h), runs each setting that ran once more and measures how it used the GPU: its memory traffic, its
// occupancy, its stalls. GRPO hides every field, so it profiles nothing.
//
// Every save_model_every steps, and once more when the training ends, it saves the model to models/<kernel>/, as
// Hugging Face keeps a model: model.safetensors holds every parameter by name, in bfloat16 (the safetensors format: an
// 8-byte header length, a JSON header naming each tensor's dtype, shape and byte range, then the raw bytes, so loading
// it runs no code); config.json holds the sizes and what a loader needs to feed it the same tokens, each number's mean
// and spread among them; and dictionary.json is the tokenizer's copy. The names are the tensors' fields, as PyTorch
// names a module's tensors:
//
//     embedding_table, value_weight          {vocab_size, embedding_dim}
//     blocks.<b>.ln1.weight, .bias           {embedding_dim}
//     blocks.<b>.qkv.weight, .bias           {3 x embedding_dim, embedding_dim}, {3 x embedding_dim}
//     blocks.<b>.attention_out.weight, .bias {embedding_dim, embedding_dim}, {embedding_dim}
//     blocks.<b>.ln2.weight, .bias           {embedding_dim}
//     blocks.<b>.mlp_up.weight, .bias        {4 x embedding_dim, embedding_dim}, {4 x embedding_dim}
//     blocks.<b>.mlp_down.weight, .bias      {embedding_dim, 4 x embedding_dim}, {embedding_dim}
//     lnf.weight, .bias                      {embedding_dim}
//     readout.weight, .bias                  {embedding_dim, embedding_dim}, {embedding_dim}
//     category.weight, .bias                 {categories, embedding_dim}, {categories rounded up to a multiple of 4}
//
// Before the training it picks validation_shape_count validation shapes at random, their sizes from outside
// data_set_config.json's lists, so the model never trains on them. Every validation_every steps of either stage, and
// once more when the training ends, the model fills in every knob of a setting for each shape, its likeliest value
// each time, and those settings are timed: it prints how close to the FP8 peak they come, their mean over the shapes.
//
// It times with the GPU's SM clock left free, as the GPU runs in use: a setting's time moves a little with the clock,
// which moves with power and heat, and the model learns through that noise. Each training setting is timed with one
// run, which adds a little more noise; the validation settings are timed with several.
//
// It names no kernel itself: the kernel is the one config.h's built_kernel_name names, whose timing program the build
// links.
//
// The model is built like main's model_8bit.cuh: every matrix product runs in 8 bits (FP8 E4M3) on the H100's tensor
// cores, while the parameters, their gradients and the activations stay in bfloat16. A setting goes in as one row of
// tokens (Tokenizer.h): one for the kernel, one for each knob, then one for each field dictionary.json names. A shown
// knob or category goes in as its value's token id; a size and a shown number as one token id each, with the
// normalized value times a learned row added to its row (token_embedding.cuh). A hidden knob or field goes in as its
// hidden token, whose id says only which one it is. The transformer's blocks let every token look at every other one,
// so the model can learn how the knobs work together. Every token's row comes out of the blocks, and the category head
// turns it into a logit for each value of each knob; at a hidden knob, the softmax over its own knob's values is the
// model's choice.
//
// Below, tokens is a row's tokens and categories the knobs' values. A batch's rows are the settings in the
// pretraining and in a pass that fills knobs in, and in GRPO's step one row for each choice the model made.
//
//     tensor                                 type in memory                  shape
//     token_ids                              int                             {settings, tokens}
//     token_values                           float                           {settings, tokens}
//     real_category_rows                     int                             {settings x tokens}
//     first_category_rows                    int                             {settings x tokens}
//     category_row_counts                    int                             {settings x tokens}
//     category_loss_scales                   float                           {settings x tokens}
//     embedding_table, value_weight          bfloat16                        {vocab_size, embedding_dim}
//     tokens, block outputs, layer norms     bfloat16                        {settings, tokens, embedding_dim}
//     qkv                                    bfloat16                        {settings, tokens, 3 x embedding_dim}
//     query, key, value                      E4M3, one float scale a row     {settings, heads, tokens, head_size}
//     attention probabilities                float                           {settings, heads, tokens, tokens}
//     mlp_up_output, gelu_output             bfloat16                        {settings, tokens, 4 x embedding_dim}
//     readout_input, readout_hidden          bfloat16                        {settings x tokens, embedding_dim}
//     category_logits, its gradient          float                           {settings x tokens, categories}
//     loss                                   float                           {1}
//     parameters, gradients                  bfloat16                        each tensor its own shape
//     master parameters                      float                           each parameter's shape
//     AdamW's moments                        E4M3, one float scale a warp    each parameter's shape
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../common/tensor.cuh"
#include "../kernels/adamw_8bit.cuh"
#include "../kernels/attention_8bit.cuh"
#include "../kernels/bidirectional_attention_8bit.cuh"
#include "../kernels/category_head.cuh"
#include "../kernels/cross_entropy_loss.cuh"
#include "../kernels/gelu_8bit.cuh"
#include "../kernels/grad_norm.cuh"
#include "../kernels/layer_norm.cuh"
#include "../kernels/linear_8bit.cuh"
#include "../kernels/residual.cuh"
#include "../kernels/token_embedding.cuh"
#include "../third_party/json.hpp"
#include "../tuner/config.h"
#include "../tuner/cuda_error.h"
#include "../tuner/kernel_profile.h"
#include "../tuner/kernel_setting_row.h"
#include "../tuner/machine_numbers.h"
#include "../tuner/timing_worker.h"
#include "../tuner/structures/train/AdamW8bitState.cuh"
#include "../tuner/structures/cost_model/CostModelParameters.cuh"
#include "../tuner/structures/cost_model/CostModelActivations.cuh"
#include "../tuner/structures/train/CostModelAdamWState.cuh"
#include "../tuner/structures/cost_model/CostModelBlockParameters.cuh"
#include "../tuner/structures/cost_model/CostModelBlockActivations.cuh"
#include "../tuner/structures/train/CostModelTrainState.cuh"
#include "../tuner/structures/cost_model/CostModelWorkspace.cuh"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/CompiledKnob.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/run/KernelRunResult.h"
#include "../tuner/structures/run/KernelSetting.h"
#include "../tuner/structures/run/KernelSettingRow.h"
#include "../tuner/structures/run/ProfileConfig.h"
#include "../tuner/structures/run/TimingRequest.h"
#include "../tuner/structures/run/TimingWorker.h"
#include "../tuner/structures/build/Knob.h"
#include "../tuner/structures/cost_model/NumberStatistic.h"
#include "../tuner/structures/cost_model/RowToken.h"
#include "../tuner/structures/cost_model/Tokenizer.h"
#include "../tuner/structures/train/FilledKernelSetting.h"
#include "../tuner/structures/train/KnobDistribution.h"
#include "../tuner/structures/train/TrainStepResult.h"
#include "../tuner/structures/train/TrainBatch.h"
#include "../tuner/structures/train/ValidationResult.h"

namespace tuner {

// The learning rate's cosine needs it.
constexpr float pi = 3.14159265f;
// A GRPO step's settings are whole groups.
static_assert(batch_settings % grpo_group_settings == 0, "batch_settings must be a multiple of grpo_group_settings");
// AdamW steps a tensor 4 values at a time, so a bias with fewer values is padded to a multiple of 4.
constexpr std::size_t adamw_value_multiple = 4;
// The CUDA call that copies a tensor's values to the CPU for a save, named in its error.
constexpr const char* cuda_copy_name = "cudaMemcpy";
// The names a save gives the model's tensors, in list_tensors' order. Each block's names follow blocks.<b>.
constexpr std::array<const char*, 2> embedding_tensor_names = {"embedding_table", "value_weight"};
constexpr const char* block_name_prefix = "blocks.";
constexpr std::array<const char*, 12> block_tensor_names = {"ln1.weight", "ln1.bias", "qkv.weight", "qkv.bias", "attention_out.weight", "attention_out.bias", "ln2.weight", "ln2.bias", "mlp_up.weight", "mlp_up.bias", "mlp_down.weight", "mlp_down.bias"};
constexpr std::array<const char*, 6> head_tensor_names = {"lnf.weight", "lnf.bias", "readout.weight", "readout.bias", "category.weight", "category.bias"};

CostModelTrainState make_cost_model_train_state(std::size_t vocab_size, std::size_t category_count);
CostModelParameters make_cost_model_parameters(std::size_t vocab_size, std::size_t category_count);
void init_cost_model_parameters(const CostModelParameters& cost_model_parameters);
CostModelAdamWState make_cost_model_adamw_state(const CostModelParameters& cost_model_parameters, const CostModelParameters& gradients);
std::vector<Tensor> list_tensors(const CostModelParameters& cost_model_parameters);
AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient);
CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t token_count, std::size_t category_count);
CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t token_count, std::size_t category_count);
std::size_t count_parameters(const CostModelParameters& cost_model_parameters);
int compute_train_steps(std::size_t parameter_count, std::size_t token_count);
void print_training_setup(const std::string& settings_path, std::size_t knob_count, std::size_t fillable_knob_count, std::size_t token_count, std::size_t vocab_size, std::size_t category_count, std::size_t parameter_count, int train_steps, const std::map<std::string, double>& machine_numbers);
std::vector<std::vector<int>> make_validation_shapes(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator);
std::vector<int> make_validation_shape(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator);
int pick_unlisted_size(const std::vector<int>& listed_sizes, std::mt19937& validation_generator);
KernelRunResult time_kernel_setting(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const KernelSetting& kernel_setting, int warmup_run_count, int timed_run_count);
void print_crashed_setting(const KernelSetting& kernel_setting, const std::vector<int>& compiled_values);
std::string join_values(const std::vector<int>& values, const char* separator);
void profile_kernel_setting_rows(std::vector<KernelSettingRow>& kernel_setting_rows, const std::vector<std::string>& profile_command, const std::string& profile_log_path, const ProfileConfig& profile_config);
std::size_t run_profile_session(std::vector<KernelSettingRow>& kernel_setting_rows, std::size_t first_row_index, const std::vector<std::string>& profile_command, const std::string& profile_log_path, const ProfileConfig& profile_config);
void print_unprofiled_settings(std::size_t sent_count, std::size_t profiled_count, bool crashed);
std::string make_model_folder();
nlohmann::ordered_json make_model_config(const std::vector<std::string>& knob_names, std::size_t vocab_size, std::size_t token_count, double peak_fp8_tflops, const std::map<std::string, NumberStatistic>& number_statistics);
std::vector<KernelSettingRow> time_train_batch(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const std::vector<std::string>& knob_names, const KernelBuildConfig& kernel_build_config, const std::map<std::string, double>& machine_numbers, std::ifstream& settings_file);
TrainBatch make_train_batch(const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::vector<KernelSettingRow>& kernel_setting_rows, const std::map<std::string, NumberStatistic>& number_statistics, std::mt19937& train_generator);
std::set<std::string> pick_hidden_names(const std::vector<std::string>& names, double hide_chance, std::mt19937& train_generator);
TrainBatch lay_out_train_batch(const std::vector<std::vector<RowToken>>& all_row_tokens, const std::vector<std::vector<float>>& all_loss_scales, std::size_t row_count, std::size_t token_count);
TrainStepResult train_cost_model_step(const CostModelTrainState& cost_model_train_state, const CostModelActivations& activations, const CostModelWorkspace& workspace, const TrainBatch& train_batch, int step_number, float learning_rate);
void copy_train_batch(const CostModelActivations& activations, const TrainBatch& train_batch);
float make_learning_rate(int stage_step_number, int stage_steps, int stage_warmup_steps, float peak_learning_rate);
TrainStepResult run_train_step(const CostModelParameters& cost_model_parameters, const CostModelParameters& gradients, const CostModelAdamWState& cost_model_adamw_state, const CostModelActivations& activations, const CostModelWorkspace& workspace, int step_number, float learning_rate);
void run_forward(const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlockParameters& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
float run_loss(const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_backward(const CostModelParameters& gradients, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_backward(const Tensor& input_grad, const CostModelBlockParameters& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlockParameters& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
void run_adamw_step(const CostModelAdamWState& cost_model_adamw_state, int step_number, float learning_rate);
void print_train_step(const TrainStepResult& train_step_result, int step_number);
std::vector<FilledKernelSetting> make_grpo_settings(const std::vector<KernelSetting>& data_set_kernel_settings, const std::vector<std::string>& fillable_knob_names, std::mt19937& train_generator);
std::vector<std::string> pick_grpo_hidden_knob_names(const std::vector<std::string>& fillable_knob_names, std::mt19937& train_generator);
void fill_knobs_by_sampling(std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace, std::mt19937& train_generator);
void fill_knobs_by_likeliest_values(std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace);
bool has_hidden_knobs(const std::vector<FilledKernelSetting>& filled_kernel_settings);
std::vector<KnobDistribution> compute_next_knob_distributions(const std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace);
TrainBatch make_fill_batch(const std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics);
KnobDistribution make_knob_distribution(const std::vector<float>& category_logits, std::size_t logits_offset, const std::string& knob_name, const Tokenizer& tokenizer);
std::size_t find_knob_index(const std::vector<std::string>& knob_names, const std::string& knob_name);
int sample_knob_value(const KnobDistribution& knob_distribution, const Tokenizer& tokenizer, std::mt19937& train_generator);
int pick_likeliest_knob_value(const KnobDistribution& knob_distribution, const Tokenizer& tokenizer);
void fill_knob(FilledKernelSetting& filled_kernel_setting, const std::string& knob_name, int knob_value, const std::vector<std::string>& knob_names);
std::vector<double> time_filled_kernel_settings(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const std::vector<FilledKernelSetting>& filled_kernel_settings, int warmup_run_count, int timed_run_count);
std::vector<float> make_grpo_advantages(const std::vector<double>& setting_tflops, double peak_fp8_tflops);
TrainBatch make_grpo_batch(const std::vector<FilledKernelSetting>& filled_kernel_settings, const std::vector<float>& grpo_advantages, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, std::size_t row_count);
float compute_mean_peak_percent(const std::vector<double>& setting_tflops, double peak_fp8_tflops);
float convert_tflops_to_peak_percent(double tflops, double peak_fp8_tflops);
void print_grpo_step(const TrainStepResult& train_step_result, float mean_peak_percent, int step_number);
ValidationResult run_validation(const std::vector<std::vector<int>>& validation_shapes, const KernelSetting& stand_in_kernel_setting, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::vector<std::string>& fillable_knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace, TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, double peak_fp8_tflops);
void print_validation_result(const ValidationResult& validation_result, int step_number);
void save_cost_model(const CostModelParameters& cost_model_parameters, const nlohmann::ordered_json& model_config_json, const std::string& model_folder, int step_number);
std::vector<std::string> list_tensor_names(std::size_t saved_block_count);
void write_safetensors(const std::vector<Tensor>& tensors, const std::vector<std::string>& tensor_names, const std::string& path);
std::string make_safetensors_header(const std::vector<Tensor>& tensors, const std::vector<std::string>& tensor_names);
const char* make_safetensors_dtype_text(DType dtype);
void write_number(std::ofstream& model_file, std::uint64_t number);
void write_tensor_values(std::ofstream& model_file, const Tensor& tensor);
void write_model_config(const nlohmann::ordered_json& model_config_json, int step_number, const std::string& path);
void copy_dictionary(const std::string& path);
void print_saved_model(const std::string& model_folder, int step_number);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::string settings_path = KernelSetting::make_settings_path(built_kernel_name);

    const Tokenizer tokenizer;
    const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);
    const std::size_t knob_count = knob_names.size();
    const std::vector<std::string> fillable_knob_names = tokenizer.list_fillable_knob_names(knob_names);
    const std::size_t fillable_knob_count = fillable_knob_names.size();
    const std::size_t vocab_size = tokenizer.get_vocab_size();
    // A row is the kernel's token, the knobs' and the fields'; the category head has a row for each value of each knob.
    const std::size_t token_count = tokenizer.count_row_tokens(knob_count);
    const std::size_t category_count = tokenizer.count_category_rows();
    // A GRPO step trains on one row for each choice the model made: at most one for each fillable knob of each setting.
    const std::size_t grpo_rows = batch_settings * fillable_knob_count;
    // The GPU's numbers go into every row, and every timed setting is compared with its FP8 peak at its top SM clock.
    const std::map<std::string, double> machine_numbers = read_machine_numbers();
    const double peak_fp8_tflops = machine_numbers.at(peak_fp8_tflops_key);

    // The model, and the buffers of one batch, made once: every step uses them. A GRPO step's rows need buffers of
    // their own, since there are more of them.
    const CostModelTrainState cost_model_train_state = make_cost_model_train_state(vocab_size, category_count);
    const CostModelParameters& cost_model_parameters = cost_model_train_state.get_cost_model_parameters();
    const CostModelActivations activations = make_cost_model_activations(batch_settings, token_count, category_count);
    const CostModelWorkspace workspace = make_cost_model_workspace(batch_settings, token_count, category_count);
    const CostModelActivations grpo_activations = make_cost_model_activations(grpo_rows, token_count, category_count);
    const CostModelWorkspace grpo_workspace = make_cost_model_workspace(grpo_rows, token_count, category_count);
    const std::size_t parameter_count = count_parameters(cost_model_parameters);
    const int train_steps = compute_train_steps(parameter_count, token_count);
    print_training_setup(settings_path, knob_count, fillable_knob_count, token_count, vocab_size, category_count, parameter_count, train_steps, machine_numbers);

    // The settings are timed by a worker, the kernel's timing program run as a process of its own, which makes the
    // kernel's inputs once at the largest shape any setting takes.
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::vector<std::size_t> compiled_knob_places = CompiledKnob::find_compiled_knob_places(kernel_build_config, settings_path);
    const std::string timing_program_path = make_timing_program_path(built_kernel_name);
    const std::vector<std::string> timing_command = {timing_program_path};
    TimingWorker timing_worker = start_timing_worker(timing_command, worker_reply_seconds);
    // The copies that crashed, by their compiled knobs' values: their later settings count as crashed without a run.
    std::set<std::vector<int>> crashed_compiled_values;
    // The pretraining's settings that ran are profiled by a second worker, the same timing program run under Nsight
    // Compute.
    const ProfileConfig profile_config = ProfileConfig::read_profile_config();
    const std::string profile_log_path = make_profile_log_path(built_kernel_name);
    const std::vector<std::string> profile_command = make_profile_command(timing_program_path, profile_config, profile_log_path);

    // Every data set setting: each GRPO group starts from one. The validation hides every knob but the sizes, so the
    // first one's values only stand in for the knobs until the model fills them in.
    std::ifstream data_set_file = KernelSetting::open_settings_file(settings_path);
    const std::vector<KernelSetting> data_set_kernel_settings = KernelSetting::take_next_settings(data_set_file, data_set_settings);
    if (data_set_kernel_settings.empty()) throw Error(error_message::not_found, settings_path);
    const KernelSetting& stand_in_kernel_setting = data_set_kernel_settings[0];
    // The validation shapes, picked once, at sizes the data set does not list.
    std::mt19937 validation_generator(validation_seed);
    const std::vector<std::vector<int>> validation_shapes = make_validation_shapes(kernel_build_config, validation_generator);
    std::mt19937 train_generator(train_seed);

    // The first pretraining batch is timed before the steps: every number goes into the model as its distance from its
    // mean over this batch, in its spreads, for the whole training.
    std::ifstream settings_file = KernelSetting::open_settings_file(settings_path);
    std::vector<KernelSettingRow> train_kernel_setting_rows = time_train_batch(timing_worker, crashed_compiled_values, compiled_knob_places, knob_names, kernel_build_config, machine_numbers, settings_file);
    profile_kernel_setting_rows(train_kernel_setting_rows, profile_command, profile_log_path, profile_config);
    const std::map<std::string, NumberStatistic> number_statistics = tokenizer.make_number_statistics(train_kernel_setting_rows);

    // The pretraining: each step trains on settings of its own, the data set's next rows, which data_set.h made random.
    // AdamW counts its steps from 1: its first step divides by 1 - beta^step, which is 0 at step 0.
    const std::string model_folder = make_model_folder();
    const nlohmann::ordered_json model_config_json = make_model_config(knob_names, vocab_size, token_count, peak_fp8_tflops, number_statistics);
    int trained_steps = 0;
    for (int step_number = 1; step_number <= train_steps; ++step_number) {
      // The first step's batch was timed and profiled before the steps.
      if (step_number > 1) {
        train_kernel_setting_rows = time_train_batch(timing_worker, crashed_compiled_values, compiled_knob_places, knob_names, kernel_build_config, machine_numbers, settings_file);
        profile_kernel_setting_rows(train_kernel_setting_rows, profile_command, profile_log_path, profile_config);
      }
      // A batch short of batch_settings means the data set ran out: every setting in it is timed.
      const bool is_batch_full = train_kernel_setting_rows.size() == batch_settings;
      if (!is_batch_full) break;
      const TrainBatch train_batch = make_train_batch(tokenizer, knob_names, train_kernel_setting_rows, number_statistics, train_generator);
      const float learning_rate = make_learning_rate(step_number, train_steps, warmup_steps, adamw_learning_rate);
      const TrainStepResult train_step_result = train_cost_model_step(cost_model_train_state, activations, workspace, train_batch, step_number, learning_rate);
      print_train_step(train_step_result, step_number);
      trained_steps = step_number;
      const bool is_validation_step = step_number % validation_every == 0;
      if (is_validation_step) {
        const ValidationResult validation_result = run_validation(validation_shapes, stand_in_kernel_setting, tokenizer, knob_names, fillable_knob_names, number_statistics, cost_model_parameters, activations, workspace, timing_worker, crashed_compiled_values, compiled_knob_places, peak_fp8_tflops);
        print_validation_result(validation_result, step_number);
      }
      const bool is_save_step = step_number % save_model_every == 0;
      if (is_save_step) {
        save_cost_model(cost_model_parameters, model_config_json, model_folder, step_number);
        print_saved_model(model_folder, step_number);
      }
    }

    // GRPO: each step the model fills in the settings of its groups, which are timed and compared. Its steps go on
    // counting from the pretraining's, so AdamW keeps correcting its moments as one run.
    const int pretrained_steps = trained_steps;
    for (int grpo_step_number = 1; grpo_step_number <= grpo_steps; ++grpo_step_number) {
      const int step_number = pretrained_steps + grpo_step_number;
      std::vector<FilledKernelSetting> grpo_kernel_settings = make_grpo_settings(data_set_kernel_settings, fillable_knob_names, train_generator);
      fill_knobs_by_sampling(grpo_kernel_settings, tokenizer, knob_names, number_statistics, cost_model_parameters, activations, workspace, train_generator);
      const std::vector<double> setting_tflops = time_filled_kernel_settings(timing_worker, crashed_compiled_values, compiled_knob_places, grpo_kernel_settings, train_warmup_run_count, train_timed_run_count);
      const std::vector<float> grpo_advantages = make_grpo_advantages(setting_tflops, peak_fp8_tflops);
      const TrainBatch grpo_batch = make_grpo_batch(grpo_kernel_settings, grpo_advantages, tokenizer, knob_names, number_statistics, grpo_rows);
      const float learning_rate = make_learning_rate(grpo_step_number, grpo_steps, grpo_warmup_steps, grpo_learning_rate);
      const TrainStepResult train_step_result = train_cost_model_step(cost_model_train_state, grpo_activations, grpo_workspace, grpo_batch, step_number, learning_rate);
      const float mean_peak_percent = compute_mean_peak_percent(setting_tflops, peak_fp8_tflops);
      print_grpo_step(train_step_result, mean_peak_percent, step_number);
      trained_steps = step_number;
      const bool is_validation_step = step_number % validation_every == 0;
      if (is_validation_step) {
        const ValidationResult validation_result = run_validation(validation_shapes, stand_in_kernel_setting, tokenizer, knob_names, fillable_knob_names, number_statistics, cost_model_parameters, activations, workspace, timing_worker, crashed_compiled_values, compiled_knob_places, peak_fp8_tflops);
        print_validation_result(validation_result, step_number);
      }
      const bool is_save_step = step_number % save_model_every == 0;
      if (is_save_step) {
        save_cost_model(cost_model_parameters, model_config_json, model_folder, step_number);
        print_saved_model(model_folder, step_number);
      }
    }

    // The last validation times its settings too, so it runs before the worker stops.
    const ValidationResult final_validation_result = run_validation(validation_shapes, stand_in_kernel_setting, tokenizer, knob_names, fillable_knob_names, number_statistics, cost_model_parameters, activations, workspace, timing_worker, crashed_compiled_values, compiled_knob_places, peak_fp8_tflops);
    print_validation_result(final_validation_result, trained_steps);
    stop_timing_worker(timing_worker);
    // The last steps since the last save, or every step when the data set ran out early.
    save_cost_model(cost_model_parameters, model_config_json, model_folder, trained_steps);
    print_saved_model(model_folder, trained_steps);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Makes the model ready to train: its parameters with their first values, their gradients at 0, and AdamW's state at
/// its start.
///
///   vocab_size       how many token ids there are, 0 included
///   category_count   how many values the knobs have, all together
CostModelTrainState make_cost_model_train_state(std::size_t vocab_size, std::size_t category_count) {
  const CostModelParameters cost_model_parameters = make_cost_model_parameters(vocab_size, category_count);
  const CostModelParameters gradients = make_cost_model_parameters(vocab_size, category_count);
  init_cost_model_parameters(cost_model_parameters);
  // After the first values, since AdamW's master copies start as them.
  const CostModelAdamWState cost_model_adamw_state = make_cost_model_adamw_state(cost_model_parameters, gradients);

  CostModelTrainState cost_model_train_state;
  cost_model_train_state.set_cost_model_parameters(cost_model_parameters);
  cost_model_train_state.set_gradients(gradients);
  cost_model_train_state.set_cost_model_adamw_state(cost_model_adamw_state);
  return cost_model_train_state;
}

/// Returns the model's tensors, every one 0 and in GPU memory of its own. The same shapes hold the parameters and the
/// gradients.
///
///   vocab_size       how many token ids there are, 0 included
///   category_count   how many values the knobs have, all together
CostModelParameters make_cost_model_parameters(std::size_t vocab_size, std::size_t category_count) {
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const Tensor embedding_table = Tensor::zeros({vocab_size, embedding_dim}, DType::BFloat16);
  const Tensor value_weight = Tensor::zeros({vocab_size, embedding_dim}, DType::BFloat16);

  std::vector<CostModelBlockParameters> blocks(block_count);
  for (CostModelBlockParameters& block : blocks) {
    const Tensor qkv_weight = Tensor::zeros({qkv_dim, embedding_dim}, DType::BFloat16);
    const Tensor attention_out_weight = Tensor::zeros({embedding_dim, embedding_dim}, DType::BFloat16);
    const Tensor mlp_up_weight = Tensor::zeros({mlp_dim, embedding_dim}, DType::BFloat16);
    const Tensor mlp_down_weight = Tensor::zeros({embedding_dim, mlp_dim}, DType::BFloat16);
    const Tensor qkv_bias = Tensor::zeros({qkv_dim}, DType::BFloat16);
    const Tensor attention_out_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor mlp_up_bias = Tensor::zeros({mlp_dim}, DType::BFloat16);
    const Tensor mlp_down_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln1_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln1_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln2_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln2_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    block.set_qkv_weight(qkv_weight);
    block.set_attention_out_weight(attention_out_weight);
    block.set_mlp_up_weight(mlp_up_weight);
    block.set_mlp_down_weight(mlp_down_weight);
    block.set_qkv_bias(qkv_bias);
    block.set_attention_out_bias(attention_out_bias);
    block.set_mlp_up_bias(mlp_up_bias);
    block.set_mlp_down_bias(mlp_down_bias);
    block.set_ln1_weight(ln1_weight);
    block.set_ln1_bias(ln1_bias);
    block.set_ln2_weight(ln2_weight);
    block.set_ln2_bias(ln2_bias);
  }

  const Tensor lnf_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor lnf_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor readout_weight = Tensor::zeros({embedding_dim, embedding_dim}, DType::BFloat16);
  const Tensor readout_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
  // Only the first category_count bias values are used; the rest pad it for AdamW.
  const std::size_t category_bias_size = CEIL_DIV(category_count, adamw_value_multiple) * adamw_value_multiple;
  const Tensor category_weight = Tensor::zeros({category_count, embedding_dim}, DType::BFloat16);
  const Tensor category_bias = Tensor::zeros({category_bias_size}, DType::BFloat16);

  CostModelParameters cost_model_parameters;
  cost_model_parameters.set_embedding_table(embedding_table);
  cost_model_parameters.set_value_weight(value_weight);
  cost_model_parameters.set_blocks(blocks);
  cost_model_parameters.set_lnf_weight(lnf_weight);
  cost_model_parameters.set_lnf_bias(lnf_bias);
  cost_model_parameters.set_readout_weight(readout_weight);
  cost_model_parameters.set_readout_bias(readout_bias);
  cost_model_parameters.set_category_weight(category_weight);
  cost_model_parameters.set_category_bias(category_bias);
  return cost_model_parameters;
}

/// Gives the model's parameters their first values. The table, value_weight and every weight start as small random
/// numbers, so no token or path outweighs the others; the layer norms start by leaving their input as it is, scale 1
/// and shift 0; the biases stay at the 0 make_cost_model_parameters gave them.
///
///   cost_model_parameters   the parameters; written
void init_cost_model_parameters(const CostModelParameters& cost_model_parameters) {
  Tensor::manual_seed(cost_model_seed);
  const Tensor& embedding_table = cost_model_parameters.get_embedding_table();
  const Tensor& value_weight = cost_model_parameters.get_value_weight();
  embedding_table.normal_(0.0f, init_std);
  value_weight.normal_(0.0f, init_std);

  const std::vector<CostModelBlockParameters>& blocks = cost_model_parameters.get_blocks();
  for (const CostModelBlockParameters& block : blocks) {
    const Tensor& qkv_weight = block.get_qkv_weight();
    const Tensor& attention_out_weight = block.get_attention_out_weight();
    const Tensor& mlp_up_weight = block.get_mlp_up_weight();
    const Tensor& mlp_down_weight = block.get_mlp_down_weight();
    const Tensor& ln1_weight = block.get_ln1_weight();
    const Tensor& ln2_weight = block.get_ln2_weight();
    qkv_weight.normal_(0.0f, init_std);
    attention_out_weight.normal_(0.0f, init_std);
    mlp_up_weight.normal_(0.0f, init_std);
    mlp_down_weight.normal_(0.0f, init_std);
    ln1_weight.fill_(1.0);
    ln2_weight.fill_(1.0);
  }

  const Tensor& lnf_weight = cost_model_parameters.get_lnf_weight();
  const Tensor& readout_weight = cost_model_parameters.get_readout_weight();
  const Tensor& category_weight = cost_model_parameters.get_category_weight();
  lnf_weight.fill_(1.0);
  readout_weight.normal_(0.0f, init_std);
  category_weight.normal_(0.0f, init_std);
}

/// Returns AdamW's state at its start: for each of the model's tensors, its master copy as the tensor's values and its
/// moments at 0; and the gradient norm's buffers.
///
///   cost_model_parameters   the parameters, with their first values
///   gradients               the gradients, each the shape of its parameter
CostModelAdamWState make_cost_model_adamw_state(const CostModelParameters& cost_model_parameters, const CostModelParameters& gradients) {
  // Both lists come in the same order, so each parameter meets its own gradient.
  const std::vector<Tensor> parameters = list_tensors(cost_model_parameters);
  const std::vector<Tensor> parameter_gradients = list_tensors(gradients);
  std::vector<AdamW8bitState> adamw_8bit_states;
  for (std::size_t tensor_index = 0; tensor_index < parameters.size(); ++tensor_index) {
    const Tensor& parameter = parameters[tensor_index];
    const Tensor& gradient = parameter_gradients[tensor_index];
    const AdamW8bitState adamw_8bit_state = make_adamw_8bit_state(parameter, gradient);
    adamw_8bit_states.push_back(adamw_8bit_state);
  }

  const std::size_t gradient_norm_blocks = GRAD_NORM_BF16_BLOCKS;
  const Tensor gradient_norm = Tensor::zeros({1});
  const Tensor gradient_norm_block_sums = Tensor::zeros({2, gradient_norm_blocks});

  CostModelAdamWState cost_model_adamw_state;
  cost_model_adamw_state.set_adamw_8bit_states(adamw_8bit_states);
  cost_model_adamw_state.set_gradient_norm(gradient_norm);
  cost_model_adamw_state.set_gradient_norm_block_sums(gradient_norm_block_sums);
  return cost_model_adamw_state;
}

/// Returns every one of the model's tensors, in the order a setting passes through them.
///
///   cost_model_parameters   the parameters or the gradients
std::vector<Tensor> list_tensors(const CostModelParameters& cost_model_parameters) {
  const Tensor& embedding_table = cost_model_parameters.get_embedding_table();
  const Tensor& value_weight = cost_model_parameters.get_value_weight();
  std::vector<Tensor> tensors = {embedding_table, value_weight};

  const std::vector<CostModelBlockParameters>& blocks = cost_model_parameters.get_blocks();
  for (const CostModelBlockParameters& block : blocks) {
    const Tensor& ln1_weight = block.get_ln1_weight();
    const Tensor& ln1_bias = block.get_ln1_bias();
    const Tensor& qkv_weight = block.get_qkv_weight();
    const Tensor& qkv_bias = block.get_qkv_bias();
    const Tensor& attention_out_weight = block.get_attention_out_weight();
    const Tensor& attention_out_bias = block.get_attention_out_bias();
    const Tensor& ln2_weight = block.get_ln2_weight();
    const Tensor& ln2_bias = block.get_ln2_bias();
    const Tensor& mlp_up_weight = block.get_mlp_up_weight();
    const Tensor& mlp_up_bias = block.get_mlp_up_bias();
    const Tensor& mlp_down_weight = block.get_mlp_down_weight();
    const Tensor& mlp_down_bias = block.get_mlp_down_bias();
    const std::vector<Tensor> block_tensors = {ln1_weight, ln1_bias, qkv_weight, qkv_bias, attention_out_weight, attention_out_bias, ln2_weight, ln2_bias, mlp_up_weight, mlp_up_bias, mlp_down_weight, mlp_down_bias};
    for (const Tensor& block_tensor : block_tensors) tensors.push_back(block_tensor);
  }

  const Tensor& lnf_weight = cost_model_parameters.get_lnf_weight();
  const Tensor& lnf_bias = cost_model_parameters.get_lnf_bias();
  const Tensor& readout_weight = cost_model_parameters.get_readout_weight();
  const Tensor& readout_bias = cost_model_parameters.get_readout_bias();
  const Tensor& category_weight = cost_model_parameters.get_category_weight();
  const Tensor& category_bias = cost_model_parameters.get_category_bias();
  const std::vector<Tensor> head_tensors = {lnf_weight, lnf_bias, readout_weight, readout_bias, category_weight, category_bias};
  for (const Tensor& head_tensor : head_tensors) tensors.push_back(head_tensor);
  return tensors;
}

/// Returns AdamW's state at its start for one tensor: its master copy as the tensor's values, and its moments at 0.
///
///   parameter   the model's tensor, with its first values
///   gradient    its gradient, the same shape
AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient) {
  const Shape& shape = parameter.shape();
  const std::size_t value_count = parameter.numel();
  // One scale for each warp's values; the last warp may have fewer.
  const std::size_t values_per_scale = ADAMW_VALUES_PER_SCALE;
  const std::size_t scale_count = CEIL_DIV(value_count, values_per_scale);
  const Tensor master_parameter = parameter.to(DType::Float32);
  const Tensor m = Tensor::zeros(shape, DType::E4M3);
  const Tensor m_scales = Tensor::zeros({scale_count});
  const Tensor sqrt_v = Tensor::zeros(shape, DType::E4M3);
  const Tensor sqrt_v_scales = Tensor::zeros({scale_count});
  // As nanoGPT does: every matrix is decayed, the table and the heads' weights among them; no bias or layer norm is.
  const int dimension_count = parameter.dim();
  const bool is_decayed = dimension_count >= 2;

  AdamW8bitState adamw_8bit_state;
  adamw_8bit_state.set_parameter(parameter);
  adamw_8bit_state.set_gradient(gradient);
  adamw_8bit_state.set_master_parameter(master_parameter);
  adamw_8bit_state.set_m(m);
  adamw_8bit_state.set_m_scales(m_scales);
  adamw_8bit_state.set_sqrt_v(sqrt_v);
  adamw_8bit_state.set_sqrt_v_scales(sqrt_v_scales);
  adamw_8bit_state.set_is_decayed(is_decayed);
  return adamw_8bit_state;
}

/// Returns the buffers the forward writes and the backward reads, for a batch of this many settings, each a row of
/// token_count tokens. The products take every token of every setting as a row, in multiples of
/// ROUND_8BIT_ROW_LENGTH_MULTIPLE, so settings must be one too.
///
///   settings         how many settings the batch has
///   token_count      how many tokens a setting's row has
///   category_count   how many values the knobs have, all together
CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t token_count, std::size_t category_count) {
  const std::size_t token_rows = settings * token_count;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const std::size_t head_size = ATTENTION_8BIT_HEAD_SIZE;
  const std::size_t head_count = embedding_dim / head_size;
  const Tensor token_ids = Tensor::zeros({settings, token_count}, DType::Int32);
  const Tensor token_values = Tensor::zeros({settings, token_count});
  const Tensor real_category_rows = Tensor::zeros({token_rows}, DType::Int32);
  const Tensor first_category_rows = Tensor::zeros({token_rows}, DType::Int32);
  const Tensor category_row_counts = Tensor::zeros({token_rows}, DType::Int32);
  const Tensor category_loss_scales = Tensor::zeros({token_rows});
  const Tensor tokens = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);

  std::vector<CostModelBlockActivations> all_block_activations(block_count);
  std::vector<Tensor> block_outputs;
  for (CostModelBlockActivations& block_activations : all_block_activations) {
    const Tensor ln1_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln1_mean = Tensor::zeros({settings, token_count});
    const Tensor ln1_rstd = Tensor::zeros({settings, token_count});
    const Tensor attention_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor attention_probabilities = Tensor::zeros({settings, head_count, token_count, token_count});
    const Tensor query_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor key_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor value_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor query_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor key_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor value_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor residual2 = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln2_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln2_mean = Tensor::zeros({settings, token_count});
    const Tensor ln2_rstd = Tensor::zeros({settings, token_count});
    const Tensor mlp_up_output = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
    const Tensor gelu_output = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
    block_activations.set_ln1_output(ln1_output);
    block_activations.set_ln1_mean(ln1_mean);
    block_activations.set_ln1_rstd(ln1_rstd);
    block_activations.set_attention_output(attention_output);
    block_activations.set_attention_probabilities(attention_probabilities);
    block_activations.set_query_8bit(query_8bit);
    block_activations.set_key_8bit(key_8bit);
    block_activations.set_value_8bit(value_8bit);
    block_activations.set_query_scales(query_scales);
    block_activations.set_key_scales(key_scales);
    block_activations.set_value_scales(value_scales);
    block_activations.set_residual2(residual2);
    block_activations.set_ln2_output(ln2_output);
    block_activations.set_ln2_mean(ln2_mean);
    block_activations.set_ln2_rstd(ln2_rstd);
    block_activations.set_mlp_up_output(mlp_up_output);
    block_activations.set_gelu_output(gelu_output);

    const Tensor block_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    block_outputs.push_back(block_output);
  }

  const Tensor lnf_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor lnf_mean = Tensor::zeros({settings, token_count});
  const Tensor lnf_rstd = Tensor::zeros({settings, token_count});
  const Tensor readout_input = Tensor::zeros({token_rows, embedding_dim}, DType::BFloat16);
  const Tensor readout_hidden = Tensor::zeros({token_rows, embedding_dim}, DType::BFloat16);
  const Tensor category_logits = Tensor::zeros({token_rows, category_count});

  CostModelActivations activations;
  activations.set_token_ids(token_ids);
  activations.set_token_values(token_values);
  activations.set_real_category_rows(real_category_rows);
  activations.set_first_category_rows(first_category_rows);
  activations.set_category_row_counts(category_row_counts);
  activations.set_category_loss_scales(category_loss_scales);
  activations.set_tokens(tokens);
  activations.set_all_block_activations(all_block_activations);
  activations.set_block_outputs(block_outputs);
  activations.set_lnf_output(lnf_output);
  activations.set_lnf_mean(lnf_mean);
  activations.set_lnf_rstd(lnf_rstd);
  activations.set_readout_input(readout_input);
  activations.set_readout_hidden(readout_hidden);
  activations.set_category_logits(category_logits);
  return activations;
}

/// Returns the buffers the forward, the loss and the backward share, for a batch of this many settings. Like the
/// activations, settings must be a multiple of ROUND_8BIT_ROW_LENGTH_MULTIPLE.
///
///   settings         how many settings the batch has
///   token_count      how many tokens a setting's row has
///   category_count   how many values the knobs have, all together
CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t token_count, std::size_t category_count) {
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
  // Every product, the readout's too, takes every token of every setting as a row.
  const std::size_t token_rows = settings * token_count;
  const Tensor qkv = Tensor::zeros({settings, token_count, qkv_dim}, DType::BFloat16);
  const Tensor branch_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Linear8bitWorkspace qkv_linear(token_rows, embedding_dim, qkv_dim);
  const Linear8bitWorkspace attention_out_linear(token_rows, embedding_dim, embedding_dim);
  const Linear8bitWorkspace mlp_up_linear(token_rows, embedding_dim, mlp_dim);
  const Linear8bitWorkspace mlp_down_linear(token_rows, mlp_dim, embedding_dim);
  const Linear8bitWorkspace readout_linear(token_rows, embedding_dim, embedding_dim);
  const Tensor category_logits_grad = Tensor::zeros({token_rows, category_count});
  const Tensor loss = Tensor::zeros({1});
  const Tensor readout_input_grad = Tensor::zeros({token_rows, embedding_dim}, DType::BFloat16);
  const Tensor lnf_output_grad = Tensor::zeros({token_rows, embedding_dim}, DType::BFloat16);
  const Tensor block_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor block_input_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor residual2_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor branch_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor mlp_up_output_grad = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
  const Tensor ln_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor attention_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor qkv_grad = Tensor::zeros({settings, token_count, qkv_dim}, DType::BFloat16);

  CostModelWorkspace workspace;
  workspace.set_qkv(qkv);
  workspace.set_branch_output(branch_output);
  workspace.set_qkv_linear(qkv_linear);
  workspace.set_attention_out_linear(attention_out_linear);
  workspace.set_mlp_up_linear(mlp_up_linear);
  workspace.set_mlp_down_linear(mlp_down_linear);
  workspace.set_readout_linear(readout_linear);
  workspace.set_category_logits_grad(category_logits_grad);
  workspace.set_loss(loss);
  workspace.set_readout_input_grad(readout_input_grad);
  workspace.set_lnf_output_grad(lnf_output_grad);
  workspace.set_block_output_grad(block_output_grad);
  workspace.set_block_input_grad(block_input_grad);
  workspace.set_residual2_grad(residual2_grad);
  workspace.set_branch_output_grad(branch_output_grad);
  workspace.set_mlp_up_output_grad(mlp_up_output_grad);
  workspace.set_ln_output_grad(ln_output_grad);
  workspace.set_attention_output_grad(attention_output_grad);
  workspace.set_qkv_grad(qkv_grad);
  return workspace;
}

/// Returns how many parameters the model has: the values in all its tensors.
///
///   cost_model_parameters   the model's parameters
std::size_t count_parameters(const CostModelParameters& cost_model_parameters) {
  const std::vector<Tensor> tensors = list_tensors(cost_model_parameters);
  std::size_t parameter_count = 0;
  for (const Tensor& tensor : tensors) parameter_count += tensor.numel();
  return parameter_count;
}

/// Returns how many pretraining steps the model's size calls for by Chinchilla's rule: tokens_per_parameter tokens for
/// each parameter, a setting token_count tokens, and batch_settings settings a step.
///
///   parameter_count   how many parameters the model has, as count_parameters gives it
///   token_count       how many tokens a setting's row has
int compute_train_steps(std::size_t parameter_count, std::size_t token_count) {
  const std::size_t training_tokens = parameter_count * tokens_per_parameter;
  const std::size_t training_settings = training_tokens / token_count;
  const std::size_t steps = training_settings / batch_settings;
  return static_cast<int>(steps);
}

/// Prints what the run is about to do, before its first timing: the kernel and its data set, the model's size, a row's
/// tokens and the category head, the two stages' steps, settings and learning rates, AdamW's settings, how each
/// setting is timed and profiled and how a failed one counts, the validation, the GPU's numbers, and the random
/// generators' starts.
///
///   settings_path         the data set's settings file
///   knob_count            how many knobs a setting has
///   fillable_knob_count   how many of them a row can hide: every knob but the sizes
///   token_count           how many tokens a setting's row has
///   vocab_size            how many token ids there are, 0 included
///   category_count        how many values the knobs have, all together: the category head's rows
///   parameter_count       how many parameters the model has, as count_parameters gives it
///   train_steps           the pretraining's steps, as compute_train_steps gives them
///   machine_numbers       the GPU's numbers, as read_machine_numbers gives them
void print_training_setup(const std::string& settings_path, std::size_t knob_count, std::size_t fillable_knob_count, std::size_t token_count, std::size_t vocab_size, std::size_t category_count, std::size_t parameter_count, int train_steps, const std::map<std::string, double>& machine_numbers) {
  const std::size_t training_settings = static_cast<std::size_t>(train_steps) * batch_settings;
  const std::size_t grpo_settings = static_cast<std::size_t>(grpo_steps) * batch_settings;
  // A row is the kernel's token, then the knobs', then the fields'.
  const std::size_t field_count = token_count - 1 - knob_count;
  const double sm_count = machine_numbers.at(sm_count_key);
  const double l2_megabytes = machine_numbers.at(l2_megabytes_key);
  const double peak_sm_clock_mhz = machine_numbers.at(peak_sm_clock_mhz_key);
  const double peak_fp8_tflops = machine_numbers.at(peak_fp8_tflops_key);
  const double peak_bandwidth_gigabytes_per_second = machine_numbers.at(peak_bandwidth_gigabytes_per_second_key);
  std::printf("kernel   %s | data set %s | %zu knobs, %zu of them filled in by the model\n", built_kernel_name, settings_path.c_str(), knob_count, fillable_knob_count);
  std::printf("model    %zu blocks | embedding_dim %zu | vocab_size %zu | %zu parameters | category head %zu knob values\n", block_count, embedding_dim, vocab_size, parameter_count, category_count);
  std::printf("row      %zu tokens: the kernel, %zu knobs, %zu fields | a hidden knob or field goes in as its hidden token\n", token_count, knob_count, field_count);
  std::printf("pretrain %d steps x %zu settings = %zu settings | %zu tokens a parameter | each row hides a random share of its knobs and another of its fields; the loss is on the hidden knobs\n", train_steps, batch_settings, training_settings, tokens_per_parameter);
  std::printf("grpo     %d steps x %zu settings = %zu settings | groups of %zu: a data set setting with a random share of its knobs and every field hidden, filled in by sampling | reward TFLOP/s / FP8 peak\n", grpo_steps, batch_settings, grpo_settings, grpo_group_settings);
  std::printf("lr       pretraining peak %.2e, %d warmup steps | grpo peak %.2e, %d warmup steps | each then a cosine down to %.2e\n", adamw_learning_rate, warmup_steps, grpo_learning_rate, grpo_warmup_steps, min_learning_rate);
  std::printf("adamw    beta1 %.3f | beta2 %.3f | eps %.0e | weight decay %.3f | gradient norm clipped at %.2f\n", adamw_beta1, adamw_beta2, adamw_eps, adamw_weight_decay, max_gradient_norm);
  std::printf("timing   training %d warmup + %d timed runs a setting | a failed setting trained at 0 TFLOP/s, rewarded 0 | a step printed every %d steps\n", train_warmup_run_count, train_timed_run_count, print_loss_every);
  std::printf("profile  every pretraining setting that ran, once more under Nsight Compute | %d warmup + %d timed run | its longest kernel measured\n", profile_warmup_run_count, profile_timed_run_count);
  std::printf("val      %zu shapes never trained on, every %d steps | every knob but the sizes filled in, the likeliest value each time | %d warmup + %d timed runs\n", validation_shape_count, validation_every, validation_warmup_run_count, validation_timed_run_count);
  std::printf("gpu      %.0f SMs | L2 %.0f MB | SM clock free, top %.0f MHz | FP8 peak %.1f TFLOP/s at the top clock | memory %.0f GB/s\n", sm_count, l2_megabytes, peak_sm_clock_mhz, peak_fp8_tflops, peak_bandwidth_gigabytes_per_second);
  std::printf("init     model seed %u | train seed %u | validation seed %u | init std %.3f | sizes as (log2 - %.1f) / %.1f | numbers as (log2(1 + x) - mean) / spread, over the first batch\n", cost_model_seed, train_seed, validation_seed, init_std, size_log2_mean, size_log2_spread);
  // The timing that follows takes long; flushing shows these lines before it starts.
  std::fflush(stdout);
}

/// Returns validation_shape_count shapes the model never trains on, each as make_validation_shape picks it. Two picks
/// can come out the same, though with the many sizes between the listed ones they seldom do.
///
///   kernel_build_config    the kernel, for its size knobs' lists of values
///   validation_generator   picks the sizes; it moves on
std::vector<std::vector<int>> make_validation_shapes(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator) {
  std::vector<std::vector<int>> validation_shapes;
  for (std::size_t shape_index = 0; shape_index < validation_shape_count; ++shape_index) {
    const std::vector<int> validation_shape = make_validation_shape(kernel_build_config, validation_generator);
    validation_shapes.push_back(validation_shape);
  }
  return validation_shapes;
}

/// Returns a shape the model has never trained on, its m, n and k in that order. Each size is picked at random from
/// outside its knob's list in data_set_config.json, between the list's smallest and largest; a knob with one value
/// keeps it.
///
///   kernel_build_config    the kernel, for its size knobs' lists of values
///   validation_generator   picks the sizes; it moves on
std::vector<int> make_validation_shape(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator) {
  int m = 0;
  int n = 0;
  int k = 0;
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const bool is_size = KernelSetting::is_shape_knob(knob_name);
    if (!is_size) continue;
    const std::vector<int>& listed_sizes = knob.get_values();
    const int size = pick_unlisted_size(listed_sizes, validation_generator);
    if (knob_name == m_knob_name) m = size;
    if (knob_name == n_knob_name) n = size;
    if (knob_name == k_knob_name) k = size;
  }
  const std::vector<int> validation_shape = {m, n, k};
  return validation_shape;
}

/// Returns a size picked at random from the multiples of size_multiple between the listed sizes' smallest and largest
/// that are not listed. With none, there is one listed size, and it is returned: the other sizes make the shape new.
///
///   listed_sizes           the knob's sizes in data_set_config.json
///   validation_generator   picks the size; it moves on
int pick_unlisted_size(const std::vector<int>& listed_sizes, std::mt19937& validation_generator) {
  const auto smallest_place = std::min_element(listed_sizes.begin(), listed_sizes.end());
  const auto largest_place = std::max_element(listed_sizes.begin(), listed_sizes.end());
  const int smallest_size = *smallest_place;
  const int largest_size = *largest_place;
  std::vector<int> unlisted_sizes;
  for (int size = smallest_size; size <= largest_size; size += size_multiple) {
    const auto listed_place = std::find(listed_sizes.begin(), listed_sizes.end(), size);
    const bool is_listed = listed_place != listed_sizes.end();
    if (!is_listed) unlisted_sizes.push_back(size);
  }
  if (unlisted_sizes.empty()) return smallest_size;
  const std::size_t unlisted_count = unlisted_sizes.size();
  std::uniform_int_distribution<std::size_t> size_distribution(0, unlisted_count - 1);
  const std::size_t size_index = size_distribution(validation_generator);
  return unlisted_sizes[size_index];
}

/// Times one setting through the timing worker and returns how its run ended, with its TFLOP/s and the GPU's state when
/// it ran. A setting on a copy that crashed before is not run: it is returned as crashed at once. When the setting
/// crashes, the worker is gone, and a new one is started in its place.
///
///   timing_worker             the worker that times the setting; a new one takes its place when the setting crashes
///   crashed_compiled_values   the copies that crashed, by their compiled knobs' values; a new crash is added
///   compiled_knob_places      where each compiled knob's value sits in a setting
///   kernel_setting            the setting to time
///   warmup_run_count          runs before the timed ones, not counted
///   timed_run_count           runs whose mean is the setting's time
KernelRunResult time_kernel_setting(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const KernelSetting& kernel_setting, int warmup_run_count, int timed_run_count) {
  // A crash is taken to come from what the copy was built with, so every setting on a copy that crashed once is
  // counted as crashed without being run: each copy breaks one worker at most, and a new worker takes a while to start.
  const std::vector<int> compiled_values = kernel_setting.make_compiled_values(compiled_knob_places);
  const bool has_crashed_before = crashed_compiled_values.count(compiled_values) > 0;
  if (has_crashed_before) {
    KernelRunResult crashed_result;
    crashed_result.set_status(RunStatus::crashed);
    return crashed_result;
  }

  TimingRequest timing_request;
  timing_request.set_warmup_run_count(warmup_run_count);
  timing_request.set_timed_run_count(timed_run_count);
  timing_request.set_kernel_setting(kernel_setting);
  const KernelRunResult kernel_run_result = request_timing(timing_worker, timing_request);
  const RunStatus status = kernel_run_result.get_status();
  const bool crashed = status == RunStatus::crashed;
  if (!crashed) return kernel_run_result;

  crashed_compiled_values.insert(compiled_values);
  print_crashed_setting(kernel_setting, compiled_values);
  // A copy, since the worker it comes from is replaced.
  const std::vector<std::string> command = timing_worker.get_command();
  const int reply_seconds = timing_worker.get_reply_seconds();
  timing_worker = start_timing_worker(command, reply_seconds);
  return kernel_run_result;
}

/// Prints a line for a setting that crashed: the copy it ran on, named as its object file is, and the setting.
///
///   kernel_setting    the setting that crashed
///   compiled_values   its compiled knobs' values, which name its copy
void print_crashed_setting(const KernelSetting& kernel_setting, const std::vector<int>& compiled_values) {
  const std::vector<int>& knob_values = kernel_setting.get_knob_values();
  const std::string copy_text = join_values(compiled_values, "_");
  const std::string setting_text = join_values(knob_values, ",");
  const char* copy_chars = copy_text.c_str();
  const char* setting_chars = setting_text.c_str();
  std::printf("crashed  copy %s on setting %s | a new worker started; the copy's later settings count as crashed\n", copy_chars, setting_chars);
}

/// Returns numbers as one text, with the separator between each two.
///
///   values      the numbers
///   separator   what goes between two of them
std::string join_values(const std::vector<int>& values, const char* separator) {
  std::string joined_text;
  for (std::size_t index = 0; index < values.size(); ++index) {
    const int value = values[index];
    const std::string value_text = std::to_string(value);
    if (index > 0) joined_text += separator;
    joined_text += value_text;
  }
  return joined_text;
}

/// Profiles every setting among the rows that ran, through the profile worker, and adds what it measured to their rows.
/// A setting that crashes the profile worker leaves the settings of its session without a profile, and a new worker
/// profiles the rest.
///
///   kernel_setting_rows   the batch's rows, as time_train_batch or time_validation_settings gives them; written
///   profile_command       the profile worker's command, as make_profile_command gives it
///   profile_log_path      where the profile worker writes its CSV, as make_profile_log_path gives it
///   profile_config        the metrics measured
void profile_kernel_setting_rows(std::vector<KernelSettingRow>& kernel_setting_rows, const std::vector<std::string>& profile_command, const std::string& profile_log_path, const ProfileConfig& profile_config) {
  std::size_t next_row_index = 0;
  while (next_row_index < kernel_setting_rows.size()) {
    next_row_index = run_profile_session(kernel_setting_rows, next_row_index, profile_command, profile_log_path, profile_config);
  }
}

/// Runs one profile worker over the rows from first_row_index on, until they end or a setting crashes the worker, then
/// adds what it measured to the rows it profiled, and returns the index of the first row it did not reach. Nsight
/// Compute writes its CSV as the worker ends, so the CSV is read only from a worker that ended on its own.
///
///   kernel_setting_rows   the batch's rows; written
///   first_row_index       the first row this session profiles
///   profile_command       the profile worker's command, as make_profile_command gives it
///   profile_log_path      where the profile worker writes its CSV, as make_profile_log_path gives it
///   profile_config        the metrics measured
std::size_t run_profile_session(std::vector<KernelSettingRow>& kernel_setting_rows, std::size_t first_row_index, const std::vector<std::string>& profile_command, const std::string& profile_log_path, const ProfileConfig& profile_config) {
  // An earlier session's CSV must not be read as this one's.
  std::filesystem::remove(profile_log_path);
  TimingWorker profile_worker = start_timing_worker(profile_command, profile_reply_seconds);
  // Each request's row, in the order the requests were sent: Nsight Compute lists the settings in that order.
  std::vector<std::size_t> sent_row_indices;
  std::size_t row_index = first_row_index;
  bool crashed = false;
  while (row_index < kernel_setting_rows.size() && !crashed) {
    const KernelSettingRow& kernel_setting_row = kernel_setting_rows[row_index];
    const std::size_t sent_row_index = row_index;
    ++row_index;
    const std::string& status_text = kernel_setting_row.get_category_value(status_key);
    const bool ran = status_text == ran_text;
    if (!ran) continue;
    const KernelSetting& kernel_setting = kernel_setting_row.get_kernel_setting();
    TimingRequest timing_request;
    timing_request.set_warmup_run_count(profile_warmup_run_count);
    timing_request.set_timed_run_count(profile_timed_run_count);
    timing_request.set_kernel_setting(kernel_setting);
    const KernelRunResult profile_run_result = request_timing(profile_worker, timing_request);
    const RunStatus status = profile_run_result.get_status();
    crashed = status == RunStatus::crashed;
    sent_row_indices.push_back(sent_row_index);
  }
  const std::size_t sent_count = sent_row_indices.size();
  // A worker that crashed is already ended, and its CSV may stop in the middle.
  if (crashed) {
    print_unprofiled_settings(sent_count, 0, crashed);
    return row_index;
  }
  stop_timing_worker(profile_worker);

  const std::vector<std::map<std::string, double>> setting_metric_values = read_setting_metric_values(profile_log_path, profile_config);
  const std::size_t profiled_count = setting_metric_values.size();
  // Each request runs one marker kernel, so the CSV has as many settings as requests; any other count means the
  // settings cannot be told apart.
  const bool is_count_right = profiled_count == sent_count;
  if (!is_count_right) {
    print_unprofiled_settings(sent_count, profiled_count, crashed);
    return row_index;
  }
  for (std::size_t sent_index = 0; sent_index < sent_count; ++sent_index) {
    const std::size_t profiled_row_index = sent_row_indices[sent_index];
    const std::map<std::string, double>& metric_values = setting_metric_values[sent_index];
    KernelSettingRow& kernel_setting_row = kernel_setting_rows[profiled_row_index];
    add_profile_fields(kernel_setting_row, metric_values, profile_config);
  }
  return row_index;
}

/// Prints a line for a profile session whose settings keep no profile: one of them crashed the profile worker, or
/// Nsight Compute's CSV holds another number of settings than were sent.
///
///   sent_count       the settings sent to the profile worker
///   profiled_count   the settings Nsight Compute's CSV holds
///   crashed          whether a setting crashed the profile worker
void print_unprofiled_settings(std::size_t sent_count, std::size_t profiled_count, bool crashed) {
  if (crashed) {
    std::printf("profile  a setting crashed the profile worker | the %zu settings of its session keep no profile; a new worker profiles the rest\n", sent_count);
    return;
  }
  std::printf("profile  %zu settings sent, %zu in Nsight Compute's CSV | the session's settings keep no profile\n", sent_count, profiled_count);
}

/// Returns the folder the model is saved to: default_model_folder, then the kernel's name.
std::string make_model_folder() {
  const std::string models_folder = default_model_folder;
  return models_folder + "/" + built_kernel_name;
}

/// Returns the saved model's config.json, all but the step, which each save sets: the kernel, the knobs in the order
/// their tokens go in, the model's sizes, its attention heads' size, its layer norms' epsilon, how a size is
/// normalized, a row's tokens, the FP8 peak, and each number's mean and spread.
///
///   knob_names          the knobs' names, in the order a setting's tokens go into the model
///   vocab_size          the token ids dictionary.json gives
///   token_count         how many tokens a setting's row has
///   peak_fp8_tflops     the GPU's FP8 peak at its top SM clock
///   number_statistics   each number's mean and spread, as the tokenizer's make_number_statistics gives them
nlohmann::ordered_json make_model_config(const std::vector<std::string>& knob_names, std::size_t vocab_size, std::size_t token_count, double peak_fp8_tflops, const std::map<std::string, NumberStatistic>& number_statistics) {
  nlohmann::ordered_json model_config_json;
  model_config_json[model_kernel_key] = built_kernel_name;
  model_config_json[model_step_key] = 0;
  model_config_json[model_knob_names_key] = knob_names;
  model_config_json[model_vocab_size_key] = vocab_size;
  model_config_json[model_embedding_dim_key] = embedding_dim;
  model_config_json[model_block_count_key] = block_count;
  model_config_json[model_head_size_key] = ATTENTION_8BIT_HEAD_SIZE;
  model_config_json[model_layer_norm_epsilon_key] = LAYER_NORM_BF16_EPS;
  model_config_json[model_size_log2_mean_key] = size_log2_mean;
  model_config_json[model_size_log2_spread_key] = size_log2_spread;
  model_config_json[model_row_tokens_key] = token_count;
  model_config_json[model_peak_fp8_tflops_key] = peak_fp8_tflops;
  nlohmann::ordered_json number_statistics_json;
  for (const auto& number_statistic_entry : number_statistics) {
    const std::string& number_name = number_statistic_entry.first;
    const NumberStatistic& number_statistic = number_statistic_entry.second;
    const float mean = number_statistic.get_mean();
    const float spread = number_statistic.get_spread();
    nlohmann::ordered_json number_statistic_json;
    number_statistic_json[model_mean_key] = mean;
    number_statistic_json[model_spread_key] = spread;
    number_statistics_json[number_name] = number_statistic_json;
  }
  model_config_json[model_number_statistics_key] = number_statistics_json;
  return model_config_json;
}

/// Times the data set's next settings until batch_settings of them are timed, and returns their rows. A setting that
/// failed is in the batch, at 0 TFLOP/s; one that ran too slow is skipped. A batch with fewer settings means the data
/// set ran out.
///
///   timing_worker             the worker that times the settings; a new one takes its place when a setting crashes
///   crashed_compiled_values   the copies that crashed, by their compiled knobs' values; a new crash is added
///   compiled_knob_places      where each compiled knob's value sits in a setting
///   knob_names                the knobs' names, in the order the settings give their values
///   kernel_build_config       the kernel, for the bytes of its values
///   machine_numbers           the GPU's numbers, as read_machine_numbers gives them
///   settings_file             the data set's settings file, as open_settings_file opens it; it moves past the rows
///                             read
std::vector<KernelSettingRow> time_train_batch(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const std::vector<std::string>& knob_names, const KernelBuildConfig& kernel_build_config, const std::map<std::string, double>& machine_numbers, std::ifstream& settings_file) {
  std::vector<KernelSettingRow> train_kernel_setting_rows;
  // A setting that is skipped leaves the batch short, so the next rows are read for the settings still missing.
  std::vector<KernelSetting> next_kernel_settings = KernelSetting::take_next_settings(settings_file, batch_settings);
  while (!next_kernel_settings.empty()) {
    for (const KernelSetting& kernel_setting : next_kernel_settings) {
      const KernelRunResult kernel_run_result = time_kernel_setting(timing_worker, crashed_compiled_values, compiled_knob_places, kernel_setting, train_warmup_run_count, train_timed_run_count);
      // A setting that ran too slow is neither run nor failed: it is skipped.
      const bool ran = kernel_run_result.has_run();
      const bool failed = kernel_run_result.has_failed();
      if (!ran && !failed) continue;
      const KernelSettingRow kernel_setting_row = make_kernel_setting_row(kernel_setting, kernel_run_result, kernel_build_config, knob_names, compiled_knob_places, machine_numbers);
      train_kernel_setting_rows.push_back(kernel_setting_row);
    }
    const std::size_t missing_count = batch_settings - train_kernel_setting_rows.size();
    next_kernel_settings = KernelSetting::take_next_settings(settings_file, missing_count);
  }
  return train_kernel_setting_rows;
}

/// Returns a pretraining batch's rows laid out as the model reads them. Each row draws two chances, each from 0 to 1:
/// with the first it hides each knob but the sizes, with the second each field. Every hidden knob's loss counts the
/// same, so the batch's loss is the mean over them.
///
///   tokenizer             dictionary.json's tokenizer
///   knob_names            the knobs' names, in the order the settings give their values
///   kernel_setting_rows   the batch's rows, timed and profiled
///   number_statistics     each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   train_generator       draws the chances and the knobs and fields they hide; it moves on
TrainBatch make_train_batch(const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::vector<KernelSettingRow>& kernel_setting_rows, const std::map<std::string, NumberStatistic>& number_statistics, std::mt19937& train_generator) {
  const std::vector<std::string> fillable_knob_names = tokenizer.list_fillable_knob_names(knob_names);
  const std::vector<std::string> field_names = tokenizer.list_field_names();
  // A chance drawn from 0 to 1 for each row, so some rows hide almost nothing and others almost everything, as a
  // setting the model fills in from its shape alone does.
  std::uniform_real_distribution<double> hide_chance_distribution(0.0, 1.0);
  std::vector<std::vector<RowToken>> all_row_tokens;
  std::size_t hidden_knob_count = 0;
  for (const KernelSettingRow& kernel_setting_row : kernel_setting_rows) {
    const double knob_hide_chance = hide_chance_distribution(train_generator);
    const double field_hide_chance = hide_chance_distribution(train_generator);
    const std::set<std::string> hidden_knob_names = pick_hidden_names(fillable_knob_names, knob_hide_chance, train_generator);
    const std::set<std::string> hidden_field_names = pick_hidden_names(field_names, field_hide_chance, train_generator);
    const std::vector<RowToken> row_tokens = tokenizer.convert_row_to_tokens(built_kernel_name, knob_names, kernel_setting_row, number_statistics, hidden_knob_names, hidden_field_names);
    all_row_tokens.push_back(row_tokens);
    hidden_knob_count += hidden_knob_names.size();
  }
  // A batch that hides no knob at all has no loss.
  const float loss_scale = hidden_knob_count == 0 ? 0.0f : 1.0f / static_cast<float>(hidden_knob_count);
  std::vector<std::vector<float>> all_loss_scales;
  for (const std::vector<RowToken>& row_tokens : all_row_tokens) {
    std::vector<float> loss_scales;
    for (const RowToken& row_token : row_tokens) {
      const bool has_real_category = row_token.has_real_category();
      loss_scales.push_back(has_real_category ? loss_scale : 0.0f);
    }
    all_loss_scales.push_back(loss_scales);
  }
  const std::size_t knob_count = knob_names.size();
  const std::size_t token_count = tokenizer.count_row_tokens(knob_count);
  return lay_out_train_batch(all_row_tokens, all_loss_scales, batch_settings, token_count);
}

/// Returns the names a row hides: each name, on its own, with the given chance.
///
///   names             the names it can hide
///   hide_chance       the chance it hides each, from 0 to 1
///   train_generator   draws which it hides; it moves on
std::set<std::string> pick_hidden_names(const std::vector<std::string>& names, double hide_chance, std::mt19937& train_generator) {
  std::bernoulli_distribution hide_distribution(hide_chance);
  std::set<std::string> hidden_names;
  for (const std::string& name : names) {
    const bool is_hidden = hide_distribution(train_generator);
    if (is_hidden) hidden_names.insert(name);
  }
  return hidden_names;
}

/// Returns rows of tokens laid out as the model reads them, one row after another, then rows of token id 0 with no
/// loss up to row_count, since the model's buffers hold row_count rows.
///
///   all_row_tokens    every row's tokens, as the tokenizer's convert_row_to_tokens gives them; at most row_count rows
///   all_loss_scales   for each row, how much each of its tokens' loss counts
///   row_count         how many rows the batch has
///   token_count       how many tokens a row has
TrainBatch lay_out_train_batch(const std::vector<std::vector<RowToken>>& all_row_tokens, const std::vector<std::vector<float>>& all_loss_scales, std::size_t row_count, std::size_t token_count) {
  std::vector<int> token_ids;
  std::vector<float> token_values;
  std::vector<int> real_category_rows;
  std::vector<int> first_category_rows;
  std::vector<int> category_row_counts;
  std::vector<float> category_loss_scales;
  for (std::size_t row_index = 0; row_index < all_row_tokens.size(); ++row_index) {
    const std::vector<RowToken>& row_tokens = all_row_tokens[row_index];
    const std::vector<float>& loss_scales = all_loss_scales[row_index];
    for (std::size_t token_place = 0; token_place < row_tokens.size(); ++token_place) {
      const RowToken& row_token = row_tokens[token_place];
      const int token_id = row_token.get_token_id();
      const float token_value = row_token.get_token_value();
      const int real_category_row = row_token.get_real_category_row();
      const int first_category_row = row_token.get_first_category_row();
      const int category_row_count = row_token.get_category_row_count();
      const float loss_scale = loss_scales[token_place];
      token_ids.push_back(token_id);
      token_values.push_back(token_value);
      real_category_rows.push_back(real_category_row);
      first_category_rows.push_back(first_category_row);
      category_row_counts.push_back(category_row_count);
      category_loss_scales.push_back(loss_scale);
    }
  }
  // The rows past the batch's own: no token, no loss.
  const std::size_t token_slots = row_count * token_count;
  token_ids.resize(token_slots, 0);
  token_values.resize(token_slots, 0.0f);
  real_category_rows.resize(token_slots, 0);
  first_category_rows.resize(token_slots, 0);
  category_row_counts.resize(token_slots, 0);
  category_loss_scales.resize(token_slots, 0.0f);

  TrainBatch train_batch;
  train_batch.set_token_ids(token_ids);
  train_batch.set_token_values(token_values);
  train_batch.set_real_category_rows(real_category_rows);
  train_batch.set_first_category_rows(first_category_rows);
  train_batch.set_category_row_counts(category_row_counts);
  train_batch.set_category_loss_scales(category_loss_scales);
  return train_batch;
}

/// Trains the model one step on a batch and returns what the step gave, its learning rate and its time included.
///
///   cost_model_train_state   the model, its gradients and AdamW's state; they change
///   activations              the batch's buffers, as many rows as the batch has; written
///   workspace                the buffers the step shares, for as many rows
///   train_batch              the batch, as make_train_batch or make_grpo_batch gives it
///   step_number              which step this is, counted from 1 over both stages
///   learning_rate            how far this step moves the parameters, from its stage's schedule
TrainStepResult train_cost_model_step(const CostModelTrainState& cost_model_train_state, const CostModelActivations& activations, const CostModelWorkspace& workspace, const TrainBatch& train_batch, int step_number, float learning_rate) {
  const CostModelParameters& cost_model_parameters = cost_model_train_state.get_cost_model_parameters();
  const CostModelParameters& gradients = cost_model_train_state.get_gradients();
  const CostModelAdamWState& cost_model_adamw_state = cost_model_train_state.get_cost_model_adamw_state();
  // The step's time counts copying its batch to the GPU, not timing its settings. Reading the loss and the norm back
  // waits for the GPU, so the time includes the GPU's work.
  const auto start_time = std::chrono::steady_clock::now();
  copy_train_batch(activations, train_batch);
  TrainStepResult train_step_result = run_train_step(cost_model_parameters, gradients, cost_model_adamw_state, activations, workspace, step_number, learning_rate);
  const auto end_time = std::chrono::steady_clock::now();
  const std::chrono::duration<double, std::milli> step_duration = end_time - start_time;
  const double milliseconds = step_duration.count();
  train_step_result.set_learning_rate(learning_rate);
  train_step_result.set_milliseconds(milliseconds);
  return train_step_result;
}

/// Copies a batch to the GPU, where the model reads it: its token ids and values, and at each hidden knob its real
/// value, its knob's rows and its loss scale.
///
///   activations   its token ids and values and the loss's inputs are written
///   train_batch   the batch, with as many rows as activations holds
void copy_train_batch(const CostModelActivations& activations, const TrainBatch& train_batch) {
  const Tensor& token_ids = activations.get_token_ids();
  const Tensor& token_values = activations.get_token_values();
  const Tensor& real_category_rows = activations.get_real_category_rows();
  const Tensor& first_category_rows = activations.get_first_category_rows();
  const Tensor& category_row_counts = activations.get_category_row_counts();
  const Tensor& category_loss_scales = activations.get_category_loss_scales();
  const std::vector<int>& batch_token_ids = train_batch.get_token_ids();
  const std::vector<float>& batch_token_values = train_batch.get_token_values();
  const std::vector<int>& batch_real_category_rows = train_batch.get_real_category_rows();
  const std::vector<int>& batch_first_category_rows = train_batch.get_first_category_rows();
  const std::vector<int>& batch_category_row_counts = train_batch.get_category_row_counts();
  const std::vector<float>& batch_category_loss_scales = train_batch.get_category_loss_scales();
  const int* batch_token_ids_data = batch_token_ids.data();
  const float* batch_token_values_data = batch_token_values.data();
  const int* batch_real_category_rows_data = batch_real_category_rows.data();
  const int* batch_first_category_rows_data = batch_first_category_rows.data();
  const int* batch_category_row_counts_data = batch_category_row_counts.data();
  const float* batch_category_loss_scales_data = batch_category_loss_scales.data();
  token_ids.copy_from_cpu(batch_token_ids_data);
  token_values.copy_from_cpu(batch_token_values_data);
  real_category_rows.copy_from_cpu(batch_real_category_rows_data);
  first_category_rows.copy_from_cpu(batch_first_category_rows_data);
  category_row_counts.copy_from_cpu(batch_category_row_counts_data);
  category_loss_scales.copy_from_cpu(batch_category_loss_scales_data);
}

/// Returns a step's learning rate within its stage: a straight line up to the stage's peak over its first warmup
/// steps, then half a cosine down to min_learning_rate at its last step.
///
///   stage_step_number    which step of its stage this is, from 1
///   stage_steps          the stage's steps in all
///   stage_warmup_steps   the stage's steps that rise to the peak
///   peak_learning_rate   the stage's peak
float make_learning_rate(int stage_step_number, int stage_steps, int stage_warmup_steps, float peak_learning_rate) {
  // A small learning rate at first, while AdamW's moments still know little, keeps the first steps from throwing the
  // model off.
  if (stage_step_number <= stage_warmup_steps) {
    const float warmup_share = static_cast<float>(stage_step_number) / static_cast<float>(stage_warmup_steps);
    return peak_learning_rate * warmup_share;
  }
  // How far the step is from the warmup's end to the last step: 0 there, 1 at the last step.
  const float decay_steps = static_cast<float>(stage_steps - stage_warmup_steps);
  const float progress = static_cast<float>(stage_step_number - stage_warmup_steps) / decay_steps;
  const float cosine = 0.5f * (1.0f + std::cos(pi * progress));
  return min_learning_rate + cosine * (peak_learning_rate - min_learning_rate);
}

/// Trains the model one step on a batch and returns the batch's loss before the step and the gradients' norm: the
/// forward, the loss, the backward, then one AdamW step. The step's time is left for the caller.
///
///   cost_model_parameters    the model's parameters; the step changes them
///   gradients                the parameters' gradients, all 0 before; they are 0 again after the step
///   cost_model_adamw_state   AdamW's state for each of the model's tensors; the step changes it
///   activations              holds the batch, as copy_train_batch copies it; the rest is written
///   workspace                the buffers the steps share, used only inside this call
///   step_number              which step this is, from 1
///   learning_rate            how far this step moves the parameters, from the schedule
TrainStepResult run_train_step(const CostModelParameters& cost_model_parameters, const CostModelParameters& gradients, const CostModelAdamWState& cost_model_adamw_state, const CostModelActivations& activations, const CostModelWorkspace& workspace, int step_number, float learning_rate) {
  run_forward(cost_model_parameters, activations, workspace);
  const float loss = run_loss(activations, workspace);
  run_backward(gradients, cost_model_parameters, activations, workspace);
  // AdamW's states hold the model's own tensors, so its step moves the model.
  run_adamw_step(cost_model_adamw_state, step_number, learning_rate);

  const Tensor& gradient_norm = cost_model_adamw_state.get_gradient_norm();
  const std::vector<float> gradient_norm_values = gradient_norm.tolist<float>();
  TrainStepResult train_step_result;
  train_step_result.set_loss(loss);
  train_step_result.set_gradient_norm(gradient_norm_values[0]);
  return train_step_result;
}

/// Works out every token's logits: each token's row from the table plus its value times its row of value_weight, the
/// blocks one after another, then every token's row through the final layer norm and the readout to the category head,
/// a logit for each value of each knob.
///
///   cost_model_parameters   the model's parameters
///   activations             its token_ids and token_values are read; everything else in it but the batch is written
///   workspace               the buffers the blocks and the heads share, used only inside this call
void run_forward(const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t settings = token_ids.size(0);
  const std::size_t token_count = token_ids.size(1);
  const std::size_t token_rows = settings * token_count;

  // Each token's row from the table, found by its token id, plus its value times its row of value_weight.
  const Tensor& tokens = activations.get_tokens();
  const Tensor& token_values = activations.get_token_values();
  const Tensor& embedding_table = cost_model_parameters.get_embedding_table();
  const Tensor& value_weight = cost_model_parameters.get_value_weight();
  token_embedding_forward(tokens, token_ids, token_values, embedding_table, value_weight);

  // The blocks, each one's output the next one's input.
  Tensor block_input = tokens;
  for (std::size_t block_index = 0; block_index < block_count; ++block_index) {
    const CostModelBlockParameters& block = cost_model_parameters.get_block(block_index);
    const CostModelBlockActivations& block_activations = activations.get_block_activations(block_index);
    const Tensor& block_output = activations.get_block_output(block_index);
    run_block_forward(block_output, block_input, block, block_activations, workspace);
    block_input = block_output;
  }

  // Every token's row goes on to the head: at a hidden knob, through the blocks it has taken in every other token.
  const Tensor& lnf_weight = cost_model_parameters.get_lnf_weight();
  const Tensor& lnf_bias = cost_model_parameters.get_lnf_bias();
  const Tensor& lnf_output = activations.get_lnf_output();
  const Tensor& lnf_mean = activations.get_lnf_mean();
  const Tensor& lnf_rstd = activations.get_lnf_rstd();
  layer_norm_bf16_forward(lnf_output, lnf_mean, lnf_rstd, block_input, lnf_weight, lnf_bias);

  // The readout: the linear layer and its GELU as one product, which the head reads.
  const Tensor& readout_weight = cost_model_parameters.get_readout_weight();
  const Tensor& readout_bias = cost_model_parameters.get_readout_bias();
  const Tensor& readout_input = activations.get_readout_input();
  const Tensor& readout_hidden = activations.get_readout_hidden();
  const Linear8bitWorkspace& readout_linear = workspace.get_readout_linear();
  const Tensor lnf_output_rows = lnf_output.view({token_rows, embedding_dim});
  gelu_8bit_forward(readout_input, readout_hidden, lnf_output_rows, readout_weight, readout_bias, readout_linear);

  const Tensor& category_weight = cost_model_parameters.get_category_weight();
  const Tensor& category_bias = cost_model_parameters.get_category_bias();
  const Tensor& category_logits = activations.get_category_logits();
  category_head_forward(category_logits, readout_hidden, category_weight, category_bias);
}

/// Runs one transformer block over the settings' tokens and writes its output: attention between the tokens, then the
/// MLP, each added back onto what came in. Keeps in block_activations what the block's backward reads.
///
///   output              {settings, tokens, embedding_dim}: written
///   input               the tokens coming into the block, the same shape as output
///   block               the block's parameters
///   block_activations   what this block keeps for its backward; written
///   workspace           the buffers every block shares, used only inside this call
void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlockParameters& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
  // The attention branch: each token takes in what every other token holds.
  const Tensor& ln1_weight = block.get_ln1_weight();
  const Tensor& ln1_bias = block.get_ln1_bias();
  const Tensor& ln1_output = block_activations.get_ln1_output();
  const Tensor& ln1_mean = block_activations.get_ln1_mean();
  const Tensor& ln1_rstd = block_activations.get_ln1_rstd();
  layer_norm_bf16_forward(ln1_output, ln1_mean, ln1_rstd, input, ln1_weight, ln1_bias);

  const Tensor& qkv_weight = block.get_qkv_weight();
  const Tensor& qkv_bias = block.get_qkv_bias();
  const Tensor& qkv = workspace.get_qkv();
  const Linear8bitWorkspace& qkv_linear = workspace.get_qkv_linear();
  linear_8bit_forward(qkv, ln1_output, qkv_weight, qkv_bias, qkv_linear);

  // The attention rounds query, key and value to 8 bits and keeps those copies, not qkv: qkv is in the workspace,
  // written over by the next block.
  const Tensor& attention_output = block_activations.get_attention_output();
  const Tensor& attention_probabilities = block_activations.get_attention_probabilities();
  const Tensor& query_8bit = block_activations.get_query_8bit();
  const Tensor& key_8bit = block_activations.get_key_8bit();
  const Tensor& value_8bit = block_activations.get_value_8bit();
  const Tensor& query_scales = block_activations.get_query_scales();
  const Tensor& key_scales = block_activations.get_key_scales();
  const Tensor& value_scales = block_activations.get_value_scales();
  bidirectional_attention_8bit_forward(attention_output, attention_probabilities, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales, qkv);

  const Tensor& attention_out_weight = block.get_attention_out_weight();
  const Tensor& attention_out_bias = block.get_attention_out_bias();
  const Tensor& branch_output = workspace.get_branch_output();
  const Linear8bitWorkspace& attention_out_linear = workspace.get_attention_out_linear();
  linear_8bit_forward(branch_output, attention_output, attention_out_weight, attention_out_bias, attention_out_linear);

  const Tensor& residual2 = block_activations.get_residual2();
  residual_bf16_forward(residual2, input, branch_output);

  // The MLP branch, which works on each token alone. mlp_up and its GELU run as one product.
  const Tensor& ln2_weight = block.get_ln2_weight();
  const Tensor& ln2_bias = block.get_ln2_bias();
  const Tensor& ln2_output = block_activations.get_ln2_output();
  const Tensor& ln2_mean = block_activations.get_ln2_mean();
  const Tensor& ln2_rstd = block_activations.get_ln2_rstd();
  layer_norm_bf16_forward(ln2_output, ln2_mean, ln2_rstd, residual2, ln2_weight, ln2_bias);

  const Tensor& mlp_up_weight = block.get_mlp_up_weight();
  const Tensor& mlp_up_bias = block.get_mlp_up_bias();
  const Tensor& mlp_up_output = block_activations.get_mlp_up_output();
  const Tensor& gelu_output = block_activations.get_gelu_output();
  const Linear8bitWorkspace& mlp_up_linear = workspace.get_mlp_up_linear();
  gelu_8bit_forward(mlp_up_output, gelu_output, ln2_output, mlp_up_weight, mlp_up_bias, mlp_up_linear);

  const Tensor& mlp_down_weight = block.get_mlp_down_weight();
  const Tensor& mlp_down_bias = block.get_mlp_down_bias();
  const Linear8bitWorkspace& mlp_down_linear = workspace.get_mlp_down_linear();
  linear_8bit_forward(branch_output, gelu_output, mlp_down_weight, mlp_down_bias, mlp_down_linear);

  residual_bf16_forward(output, residual2, branch_output);
}

/// Works out the loss of the forward's choices and how it changes with each logit, and returns the loss: each hidden
/// knob's scaled cross entropy, added up into one number.
///
///   activations   its category logits are read, with the batch's real values, knobs' rows and loss scales
///   workspace     its category_logits_grad and loss are written
float run_loss(const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& category_logits = activations.get_category_logits();
  const Tensor& real_category_rows = activations.get_real_category_rows();
  const Tensor& first_category_rows = activations.get_first_category_rows();
  const Tensor& category_row_counts = activations.get_category_row_counts();
  const Tensor& category_loss_scales = activations.get_category_loss_scales();
  const Tensor& category_logits_grad = workspace.get_category_logits_grad();
  const Tensor& loss = workspace.get_loss();
  cross_entropy_loss_forward_backward(loss, category_logits_grad, category_logits, real_category_rows, first_category_rows, category_row_counts, category_loss_scales);

  const std::vector<float> loss_values = loss.tolist<float>();
  return loss_values[0];
}

/// Works out every parameter's gradient from the loss's gradients of the logits, going through the forward's steps in
/// reverse: the category head, the readout, the final layer norm, the blocks from the last to the first, then the
/// embedding table and value_weight.
///
///   gradients               where every gradient goes; must be 0 before, since some are added onto
///   cost_model_parameters   the model's parameters
///   activations             what the forward kept
///   workspace               its category_logits_grad is read; its other gradient buffers are used only inside this
///                           call
void run_backward(const CostModelParameters& gradients, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t settings = token_ids.size(0);
  const std::size_t token_count = token_ids.size(1);
  const std::size_t token_rows = settings * token_count;

  // The category head writes the gradient of the readout's GELU input.
  const Tensor& readout_input_grad = workspace.get_readout_input_grad();
  const Tensor& readout_input = activations.get_readout_input();
  const Tensor& readout_hidden = activations.get_readout_hidden();
  const Tensor& category_weight_grad = gradients.get_category_weight();
  const Tensor& category_bias_grad = gradients.get_category_bias();
  const Tensor& category_logits_grad = workspace.get_category_logits_grad();
  const Tensor& category_weight = cost_model_parameters.get_category_weight();
  category_head_backward(readout_input_grad, category_weight_grad, category_bias_grad, category_logits_grad, readout_input, readout_hidden, category_weight);

  // The readout's linear layer, back to the final layer norm's output.
  const Tensor& lnf_output_grad = workspace.get_lnf_output_grad();
  const Tensor& readout_weight_grad = gradients.get_readout_weight();
  const Tensor& readout_bias_grad = gradients.get_readout_bias();
  const Tensor& lnf_output = activations.get_lnf_output();
  const Tensor& readout_weight = cost_model_parameters.get_readout_weight();
  const Linear8bitWorkspace& readout_linear = workspace.get_readout_linear();
  const Tensor lnf_output_rows = lnf_output.view({token_rows, embedding_dim});
  linear_8bit_backward(lnf_output_grad, readout_weight_grad, readout_bias_grad, readout_input_grad, lnf_output_rows, readout_weight, readout_linear);

  // The final layer norm adds its input's gradient onto the last block's output gradient, so that starts at 0.
  Tensor output_grad = workspace.get_block_output_grad();
  Tensor input_grad = workspace.get_block_input_grad();
  const Tensor& lnf_weight_grad = gradients.get_lnf_weight();
  const Tensor& lnf_bias_grad = gradients.get_lnf_bias();
  const Tensor& last_block_output = activations.get_block_output(block_count - 1);
  const Tensor& lnf_weight = cost_model_parameters.get_lnf_weight();
  const Tensor& lnf_mean = activations.get_lnf_mean();
  const Tensor& lnf_rstd = activations.get_lnf_rstd();
  const Tensor lnf_output_grad_tokens = lnf_output_grad.view({settings, token_count, embedding_dim});
  output_grad.zero_();
  layer_norm_bf16_backward(output_grad, lnf_weight_grad, lnf_bias_grad, lnf_output_grad_tokens, last_block_output, lnf_weight, lnf_mean, lnf_rstd);

  // The blocks from the last to the first. Each block's input gradient is the block before's output gradient, so the
  // two buffers swap after each block.
  const Tensor& tokens = activations.get_tokens();
  for (std::size_t step = 0; step < block_count; ++step) {
    const std::size_t block_index = block_count - 1 - step;
    const CostModelBlockParameters& block_gradients = gradients.get_block(block_index);
    const CostModelBlockParameters& block = cost_model_parameters.get_block(block_index);
    const CostModelBlockActivations& block_activations = activations.get_block_activations(block_index);
    const Tensor& block_input = block_index == 0 ? tokens : activations.get_block_output(block_index - 1);
    run_block_backward(input_grad, block_gradients, output_grad, block_input, block, block_activations, workspace);
    const Tensor next_output_grad = input_grad;
    input_grad = output_grad;
    output_grad = next_output_grad;
  }

  // The embedding table and value_weight, from the first block's input gradient.
  const Tensor& embedding_table_grad = gradients.get_embedding_table();
  const Tensor& value_weight_grad = gradients.get_value_weight();
  const Tensor& token_values = activations.get_token_values();
  token_embedding_backward(embedding_table_grad, value_weight_grad, output_grad, token_ids, token_values);
}

/// Works out one block's gradients, going through run_block_forward's steps in reverse: the MLP branch, then the
/// attention branch. Writes the gradient of the block's input and adds the block's parameter gradients onto
/// block_gradients.
///
///   input_grad          {settings, tokens, embedding_dim}: written
///   block_gradients     where the block's parameter gradients are added
///   output_grad         the gradient of the block's output, the same shape as input_grad
///   input               the block's input in the forward
///   block               the block's parameters
///   block_activations   what this block's forward kept
///   workspace           the buffers every block shares, used only inside this call
void run_block_backward(const Tensor& input_grad, const CostModelBlockParameters& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlockParameters& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
  // The MLP branch. The output was residual2 plus the branch, so both get the output's gradient as it is.
  const Tensor& residual2_grad = workspace.get_residual2_grad();
  const Tensor& branch_output_grad = workspace.get_branch_output_grad();
  residual_bf16_backward(residual2_grad, branch_output_grad, output_grad);

  const Tensor& mlp_up_output_grad = workspace.get_mlp_up_output_grad();
  const Tensor& mlp_down_weight_grad = block_gradients.get_mlp_down_weight();
  const Tensor& mlp_down_bias_grad = block_gradients.get_mlp_down_bias();
  const Tensor& gelu_output = block_activations.get_gelu_output();
  const Tensor& mlp_down_weight = block.get_mlp_down_weight();
  const Tensor& mlp_up_output = block_activations.get_mlp_up_output();
  const Linear8bitWorkspace& mlp_down_linear = workspace.get_mlp_down_linear();
  gelu_8bit_backward(mlp_up_output_grad, mlp_down_weight_grad, mlp_down_bias_grad, branch_output_grad, gelu_output, mlp_down_weight, mlp_up_output, mlp_down_linear);

  const Tensor& ln_output_grad = workspace.get_ln_output_grad();
  const Tensor& mlp_up_weight_grad = block_gradients.get_mlp_up_weight();
  const Tensor& mlp_up_bias_grad = block_gradients.get_mlp_up_bias();
  const Tensor& ln2_output = block_activations.get_ln2_output();
  const Tensor& mlp_up_weight = block.get_mlp_up_weight();
  const Linear8bitWorkspace& mlp_up_linear = workspace.get_mlp_up_linear();
  linear_8bit_backward(ln_output_grad, mlp_up_weight_grad, mlp_up_bias_grad, mlp_up_output_grad, ln2_output, mlp_up_weight, mlp_up_linear);

  // The second layer norm adds its input's gradient onto residual2_grad, which already holds the residual's part.
  const Tensor& ln2_weight_grad = block_gradients.get_ln2_weight();
  const Tensor& ln2_bias_grad = block_gradients.get_ln2_bias();
  const Tensor& residual2 = block_activations.get_residual2();
  const Tensor& ln2_weight = block.get_ln2_weight();
  const Tensor& ln2_mean = block_activations.get_ln2_mean();
  const Tensor& ln2_rstd = block_activations.get_ln2_rstd();
  layer_norm_bf16_backward(residual2_grad, ln2_weight_grad, ln2_bias_grad, ln_output_grad, residual2, ln2_weight, ln2_mean, ln2_rstd);

  // The attention branch. residual2 was the input plus the branch, so both get residual2's gradient as it is.
  residual_bf16_backward(input_grad, branch_output_grad, residual2_grad);

  const Tensor& attention_output_grad = workspace.get_attention_output_grad();
  const Tensor& attention_out_weight_grad = block_gradients.get_attention_out_weight();
  const Tensor& attention_out_bias_grad = block_gradients.get_attention_out_bias();
  const Tensor& attention_output = block_activations.get_attention_output();
  const Tensor& attention_out_weight = block.get_attention_out_weight();
  const Linear8bitWorkspace& attention_out_linear = workspace.get_attention_out_linear();
  linear_8bit_backward(attention_output_grad, attention_out_weight_grad, attention_out_bias_grad, branch_output_grad, attention_output, attention_out_weight, attention_out_linear);

  const Tensor& qkv_grad = workspace.get_qkv_grad();
  const Tensor& attention_probabilities = block_activations.get_attention_probabilities();
  const Tensor& query_8bit = block_activations.get_query_8bit();
  const Tensor& key_8bit = block_activations.get_key_8bit();
  const Tensor& value_8bit = block_activations.get_value_8bit();
  const Tensor& query_scales = block_activations.get_query_scales();
  const Tensor& key_scales = block_activations.get_key_scales();
  const Tensor& value_scales = block_activations.get_value_scales();
  bidirectional_attention_8bit_backward(qkv_grad, attention_output_grad, attention_probabilities, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales);

  const Tensor& qkv_weight_grad = block_gradients.get_qkv_weight();
  const Tensor& qkv_bias_grad = block_gradients.get_qkv_bias();
  const Tensor& ln1_output = block_activations.get_ln1_output();
  const Tensor& qkv_weight = block.get_qkv_weight();
  const Linear8bitWorkspace& qkv_linear = workspace.get_qkv_linear();
  linear_8bit_backward(ln_output_grad, qkv_weight_grad, qkv_bias_grad, qkv_grad, ln1_output, qkv_weight, qkv_linear);

  // The first layer norm adds its input's gradient onto input_grad, which already holds the residual's part.
  const Tensor& ln1_weight_grad = block_gradients.get_ln1_weight();
  const Tensor& ln1_bias_grad = block_gradients.get_ln1_bias();
  const Tensor& ln1_weight = block.get_ln1_weight();
  const Tensor& ln1_mean = block_activations.get_ln1_mean();
  const Tensor& ln1_rstd = block_activations.get_ln1_rstd();
  layer_norm_bf16_backward(input_grad, ln1_weight_grad, ln1_bias_grad, ln_output_grad, input, ln1_weight, ln1_mean, ln1_rstd);
}

/// Moves every parameter one AdamW step against its gradient, then sets every gradient back to 0 for the next
/// backward. The gradients are first clipped together to max_gradient_norm, so one large step cannot throw the model
/// off.
///
///   cost_model_adamw_state   AdamW's state for each of the model's tensors
///   step_number              which step this is, from 1; AdamW uses it to correct its moments, which start at 0
///   learning_rate            how far this step moves the parameters, from the schedule
void run_adamw_step(const CostModelAdamWState& cost_model_adamw_state, int step_number, float learning_rate) {
  // The norm of all the gradients together: from 0, each tensor's squares are added onto it in turn.
  const std::vector<AdamW8bitState>& adamw_8bit_states = cost_model_adamw_state.get_adamw_8bit_states();
  const Tensor& gradient_norm = cost_model_adamw_state.get_gradient_norm();
  const Tensor& gradient_norm_block_sums = cost_model_adamw_state.get_gradient_norm_block_sums();
  const GradNormBf16 gradient_norm_kernel(gradient_norm_block_sums);
  gradient_norm.zero_();
  for (const AdamW8bitState& adamw_8bit_state : adamw_8bit_states) {
    const Tensor& gradient = adamw_8bit_state.get_gradient();
    gradient_norm_kernel.add(gradient, gradient_norm);
  }

  // Each tensor's step, every one clipped by the same norm.
  const float* gradient_norm_data = gradient_norm.data();
  for (const AdamW8bitState& adamw_8bit_state : adamw_8bit_states) {
    const Tensor& parameter = adamw_8bit_state.get_parameter();
    const Tensor& gradient = adamw_8bit_state.get_gradient();
    const Tensor& master_parameter = adamw_8bit_state.get_master_parameter();
    const Tensor& m = adamw_8bit_state.get_m();
    const Tensor& m_scales = adamw_8bit_state.get_m_scales();
    const Tensor& sqrt_v = adamw_8bit_state.get_sqrt_v();
    const Tensor& sqrt_v_scales = adamw_8bit_state.get_sqrt_v_scales();
    nv_bfloat16* parameter_data = parameter.data_ptr<nv_bfloat16>();
    const nv_bfloat16* gradient_data = gradient.data_ptr<nv_bfloat16>();
    float* master_parameter_data = master_parameter.data();
    __nv_fp8_e4m3* m_data = m.data_ptr<__nv_fp8_e4m3>();
    float* m_scales_data = m_scales.data();
    __nv_fp8_e4m3* sqrt_v_data = sqrt_v.data_ptr<__nv_fp8_e4m3>();
    float* sqrt_v_scales_data = sqrt_v_scales.data();
    const std::size_t value_count = parameter.numel();
    // The kernel decays its first decayed_count values: all of a decayed tensor, none of any other.
    const bool is_decayed = adamw_8bit_state.is_decayed();
    const std::size_t decayed_count = is_decayed ? value_count : 0;
    adamw_update_8bit(parameter_data, gradient_data, m_data, m_scales_data, sqrt_v_data, sqrt_v_scales_data, value_count, decayed_count, gradient_norm_data, max_gradient_norm, learning_rate, adamw_beta1, adamw_beta2, adamw_eps, adamw_weight_decay, step_number, master_parameter_data);
    gradient.zero_();
  }
}

/// Prints a training step on a line of its own when it is a print_loss_every-th one: its number, its loss, the
/// gradients' norm before clipping, the learning rate, how long it took and how many settings a second it trained on.
///
///   train_step_result   what the step gave, as train_cost_model_step gives it
///   step_number         which step it was, from 1
void print_train_step(const TrainStepResult& train_step_result, int step_number) {
  const bool is_printed = step_number % print_loss_every == 0;
  if (!is_printed) return;
  const float loss = train_step_result.get_loss();
  const float gradient_norm = train_step_result.get_gradient_norm();
  const float learning_rate = train_step_result.get_learning_rate();
  const double milliseconds = train_step_result.get_milliseconds();
  const double settings = static_cast<double>(batch_settings);
  const double settings_per_second = settings * 1000.0 / milliseconds;
  std::printf("step %6d | loss %.4f | norm %.4f | lr %.2e | %.2f ms | %.0f settings/s\n", step_number, loss, gradient_norm, learning_rate, milliseconds, settings_per_second);
  // A pipe holds printed lines until its buffer fills; flushing shows each step as soon as it is trained.
  std::fflush(stdout);
}

/// Returns a GRPO step's settings: batch_settings / grpo_group_settings groups of grpo_group_settings settings each. A
/// group starts from one data set setting picked at random and hides the same knobs in each of its settings, so its
/// settings can differ only in the values the model fills in.
///
///   data_set_kernel_settings   every data set setting
///   fillable_knob_names        the knobs a setting can hide, as the tokenizer's list_fillable_knob_names gives them
///   train_generator            picks the settings and the knobs they hide; it moves on
std::vector<FilledKernelSetting> make_grpo_settings(const std::vector<KernelSetting>& data_set_kernel_settings, const std::vector<std::string>& fillable_knob_names, std::mt19937& train_generator) {
  const std::size_t group_count = batch_settings / grpo_group_settings;
  const std::size_t data_set_count = data_set_kernel_settings.size();
  std::uniform_int_distribution<std::size_t> setting_distribution(0, data_set_count - 1);
  std::vector<FilledKernelSetting> grpo_kernel_settings;
  for (std::size_t group_index = 0; group_index < group_count; ++group_index) {
    const std::size_t setting_index = setting_distribution(train_generator);
    const KernelSetting& kernel_setting = data_set_kernel_settings[setting_index];
    const std::vector<std::string> hidden_knob_names = pick_grpo_hidden_knob_names(fillable_knob_names, train_generator);
    FilledKernelSetting filled_kernel_setting;
    filled_kernel_setting.set_kernel_setting(kernel_setting);
    filled_kernel_setting.set_hidden_knob_names(hidden_knob_names);
    for (std::size_t group_setting_index = 0; group_setting_index < grpo_group_settings; ++group_setting_index) grpo_kernel_settings.push_back(filled_kernel_setting);
  }
  return grpo_kernel_settings;
}

/// Returns the knobs a GRPO group hides: each fillable knob with a chance drawn from 0 to 1 for the group, so a group can
/// hide one knob or all of them. When the chance hides none, one knob picked at random is hidden: a group with nothing
/// to fill in teaches nothing.
///
///   fillable_knob_names   the knobs a setting can hide
///   train_generator       draws the chance and the knobs it hides; it moves on
std::vector<std::string> pick_grpo_hidden_knob_names(const std::vector<std::string>& fillable_knob_names, std::mt19937& train_generator) {
  std::uniform_real_distribution<double> hide_chance_distribution(0.0, 1.0);
  const double hide_chance = hide_chance_distribution(train_generator);
  const std::set<std::string> picked_knob_names = pick_hidden_names(fillable_knob_names, hide_chance, train_generator);
  std::vector<std::string> hidden_knob_names(picked_knob_names.begin(), picked_knob_names.end());
  if (!hidden_knob_names.empty()) return hidden_knob_names;
  const std::size_t fillable_knob_count = fillable_knob_names.size();
  std::uniform_int_distribution<std::size_t> knob_distribution(0, fillable_knob_count - 1);
  const std::size_t knob_index = knob_distribution(train_generator);
  const std::string& hidden_knob_name = fillable_knob_names[knob_index];
  hidden_knob_names.push_back(hidden_knob_name);
  return hidden_knob_names;
}

/// Fills in every hidden knob of the settings, one knob of each setting at a pass: the knob the model is surest of,
/// its value drawn at random by the model's chances, so the settings of a group come out different.
///
///   filled_kernel_settings   the settings; at most batch_settings of them; written
///   tokenizer                dictionary.json's tokenizer
///   knob_names               the knobs' names, in the order the settings give their values
///   number_statistics        each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   cost_model_parameters    the model's parameters
///   activations              buffers for batch_settings rows; written
///   workspace                the buffers the forward shares
///   train_generator          draws the values; it moves on
void fill_knobs_by_sampling(std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace, std::mt19937& train_generator) {
  bool is_filling = has_hidden_knobs(filled_kernel_settings);
  while (is_filling) {
    const std::vector<KnobDistribution> knob_distributions = compute_next_knob_distributions(filled_kernel_settings, tokenizer, knob_names, number_statistics, cost_model_parameters, activations, workspace);
    for (std::size_t setting_index = 0; setting_index < filled_kernel_settings.size(); ++setting_index) {
      const KnobDistribution& knob_distribution = knob_distributions[setting_index];
      const std::string& knob_name = knob_distribution.get_knob_name();
      // A setting whose knobs are all filled in has none left.
      if (knob_name.empty()) continue;
      const int knob_value = sample_knob_value(knob_distribution, tokenizer, train_generator);
      FilledKernelSetting& filled_kernel_setting = filled_kernel_settings[setting_index];
      fill_knob(filled_kernel_setting, knob_name, knob_value, knob_names);
    }
    is_filling = has_hidden_knobs(filled_kernel_settings);
  }
}

/// Fills in every hidden knob of the settings, one knob of each setting at a pass: the knob the model is surest of,
/// with its likeliest value.
///
///   filled_kernel_settings   the settings; at most batch_settings of them; written
///   tokenizer                dictionary.json's tokenizer
///   knob_names               the knobs' names, in the order the settings give their values
///   number_statistics        each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   cost_model_parameters    the model's parameters
///   activations              buffers for batch_settings rows; written
///   workspace                the buffers the forward shares
void fill_knobs_by_likeliest_values(std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  bool is_filling = has_hidden_knobs(filled_kernel_settings);
  while (is_filling) {
    const std::vector<KnobDistribution> knob_distributions = compute_next_knob_distributions(filled_kernel_settings, tokenizer, knob_names, number_statistics, cost_model_parameters, activations, workspace);
    for (std::size_t setting_index = 0; setting_index < filled_kernel_settings.size(); ++setting_index) {
      const KnobDistribution& knob_distribution = knob_distributions[setting_index];
      const std::string& knob_name = knob_distribution.get_knob_name();
      // A setting whose knobs are all filled in has none left.
      if (knob_name.empty()) continue;
      const int knob_value = pick_likeliest_knob_value(knob_distribution, tokenizer);
      FilledKernelSetting& filled_kernel_setting = filled_kernel_settings[setting_index];
      fill_knob(filled_kernel_setting, knob_name, knob_value, knob_names);
    }
    is_filling = has_hidden_knobs(filled_kernel_settings);
  }
}

/// Returns whether any of the settings still has a hidden knob.
///
///   filled_kernel_settings   the settings
bool has_hidden_knobs(const std::vector<FilledKernelSetting>& filled_kernel_settings) {
  for (const FilledKernelSetting& filled_kernel_setting : filled_kernel_settings) {
    const std::vector<std::string>& hidden_knob_names = filled_kernel_setting.get_hidden_knob_names();
    if (!hidden_knob_names.empty()) return true;
  }
  return false;
}

/// Runs the model once over the settings as they stand and returns, for each, its chances for the hidden knob it is
/// surest of: the one whose likeliest value has the highest chance. A setting with no hidden knob gets an empty one,
/// with no knob's name.
///
///   filled_kernel_settings   the settings; at most batch_settings of them
///   tokenizer                dictionary.json's tokenizer
///   knob_names               the knobs' names, in the order the settings give their values
///   number_statistics        each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   cost_model_parameters    the model's parameters
///   activations              buffers for batch_settings rows; written
///   workspace                the buffers the forward shares
std::vector<KnobDistribution> compute_next_knob_distributions(const std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const TrainBatch fill_batch = make_fill_batch(filled_kernel_settings, tokenizer, knob_names, number_statistics);
  copy_train_batch(activations, fill_batch);
  run_forward(cost_model_parameters, activations, workspace);
  const Tensor& category_logits = activations.get_category_logits();
  const std::vector<float> category_logit_values = category_logits.tolist<float>();
  const std::size_t category_count = category_logits.size(1);
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t token_count = token_ids.size(1);

  std::vector<KnobDistribution> knob_distributions;
  for (std::size_t setting_index = 0; setting_index < filled_kernel_settings.size(); ++setting_index) {
    const FilledKernelSetting& filled_kernel_setting = filled_kernel_settings[setting_index];
    const std::vector<std::string>& hidden_knob_names = filled_kernel_setting.get_hidden_knob_names();
    KnobDistribution surest_knob_distribution;
    double surest_probability = 0.0;
    for (const std::string& hidden_knob_name : hidden_knob_names) {
      // A row's knobs come after the kernel's token.
      const std::size_t knob_index = find_knob_index(knob_names, hidden_knob_name);
      const std::size_t knob_place = 1 + knob_index;
      const std::size_t logits_offset = (setting_index * token_count + knob_place) * category_count;
      const KnobDistribution knob_distribution = make_knob_distribution(category_logit_values, logits_offset, hidden_knob_name, tokenizer);
      const std::vector<double>& probabilities = knob_distribution.get_probabilities();
      const auto likeliest_place = std::max_element(probabilities.begin(), probabilities.end());
      const double likeliest_probability = *likeliest_place;
      const bool is_surer = likeliest_probability > surest_probability;
      if (!is_surer) continue;
      surest_knob_distribution = knob_distribution;
      surest_probability = likeliest_probability;
    }
    knob_distributions.push_back(surest_knob_distribution);
  }
  return knob_distributions;
}

/// Returns the settings as they stand, laid out as the model reads them and padded with empty rows to batch_settings:
/// each hides the knobs still hidden and every field, since none of them has run. Nothing is trained on them, so no
/// token has a loss.
///
///   filled_kernel_settings   the settings; at most batch_settings of them
///   tokenizer                dictionary.json's tokenizer
///   knob_names               the knobs' names, in the order the settings give their values
///   number_statistics        each number's mean and spread, as the tokenizer's make_number_statistics gives them
TrainBatch make_fill_batch(const std::vector<FilledKernelSetting>& filled_kernel_settings, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics) {
  const std::vector<std::string> field_names = tokenizer.list_field_names();
  const std::set<std::string> hidden_field_names(field_names.begin(), field_names.end());
  std::vector<std::vector<RowToken>> all_row_tokens;
  std::vector<std::vector<float>> all_loss_scales;
  for (const FilledKernelSetting& filled_kernel_setting : filled_kernel_settings) {
    const std::vector<std::string>& still_hidden_knob_names = filled_kernel_setting.get_hidden_knob_names();
    const std::set<std::string> hidden_knob_names(still_hidden_knob_names.begin(), still_hidden_knob_names.end());
    const KernelSetting& kernel_setting = filled_kernel_setting.get_kernel_setting();
    KernelSettingRow kernel_setting_row;
    kernel_setting_row.set_kernel_setting(kernel_setting);
    const std::vector<RowToken> row_tokens = tokenizer.convert_row_to_tokens(built_kernel_name, knob_names, kernel_setting_row, number_statistics, hidden_knob_names, hidden_field_names);
    const std::vector<float> loss_scales(row_tokens.size(), 0.0f);
    all_row_tokens.push_back(row_tokens);
    all_loss_scales.push_back(loss_scales);
  }
  const std::size_t knob_count = knob_names.size();
  const std::size_t token_count = tokenizer.count_row_tokens(knob_count);
  return lay_out_train_batch(all_row_tokens, all_loss_scales, batch_settings, token_count);
}

/// Returns the model's chances for one hidden knob's values: the softmax of its knob's values' logits at its token.
///
///   category_logits   every token's logits, {settings x tokens, categories} one after another
///   logits_offset     where the knob's token's logits start among them
///   knob_name         the hidden knob
///   tokenizer         dictionary.json's tokenizer, for the knob's rows in the category head
KnobDistribution make_knob_distribution(const std::vector<float>& category_logits, std::size_t logits_offset, const std::string& knob_name, const Tokenizer& tokenizer) {
  const int first_category_row = tokenizer.find_first_category_row(knob_name);
  const std::vector<std::string> value_names = tokenizer.list_knob_value_names(knob_name);
  const std::size_t value_count = value_names.size();
  const std::size_t first_logit_index = logits_offset + static_cast<std::size_t>(first_category_row);
  // The largest logit is taken off each before the exponent, so none overflows.
  double largest_logit = category_logits[first_logit_index];
  for (std::size_t value_index = 0; value_index < value_count; ++value_index) {
    const double logit = category_logits[first_logit_index + value_index];
    if (logit > largest_logit) largest_logit = logit;
  }
  std::vector<double> probabilities;
  double exponent_sum = 0.0;
  for (std::size_t value_index = 0; value_index < value_count; ++value_index) {
    const double logit = category_logits[first_logit_index + value_index];
    const double exponent = std::exp(logit - largest_logit);
    probabilities.push_back(exponent);
    exponent_sum += exponent;
  }
  for (double& probability : probabilities) probability /= exponent_sum;

  KnobDistribution knob_distribution;
  knob_distribution.set_knob_name(knob_name);
  knob_distribution.set_first_category_row(first_category_row);
  knob_distribution.set_probabilities(probabilities);
  return knob_distribution;
}

/// Returns where a knob's value sits in a setting: its place among the knobs' names.
///
///   knob_names   the knobs' names, in the order the settings give their values
///   knob_name    the knob
std::size_t find_knob_index(const std::vector<std::string>& knob_names, const std::string& knob_name) {
  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& listed_knob_name = knob_names[knob_index];
    const bool is_found = listed_knob_name == knob_name;
    if (is_found) return knob_index;
  }
  throw Error(error_message::not_found, knob_name);
}

/// Returns a value for a hidden knob drawn at random by the model's chances.
///
///   knob_distribution   the model's chances for the knob's values
///   tokenizer           dictionary.json's tokenizer, for the value a row of the category head stands for
///   train_generator     draws the value; it moves on
int sample_knob_value(const KnobDistribution& knob_distribution, const Tokenizer& tokenizer, std::mt19937& train_generator) {
  const std::vector<double>& probabilities = knob_distribution.get_probabilities();
  std::discrete_distribution<std::size_t> value_distribution(probabilities.begin(), probabilities.end());
  const std::size_t value_index = value_distribution(train_generator);
  const int first_category_row = knob_distribution.get_first_category_row();
  const int category_row = first_category_row + static_cast<int>(value_index);
  const std::string& knob_name = knob_distribution.get_knob_name();
  return tokenizer.find_knob_value(knob_name, category_row);
}

/// Returns a hidden knob's likeliest value by the model's chances.
///
///   knob_distribution   the model's chances for the knob's values
///   tokenizer           dictionary.json's tokenizer, for the value a row of the category head stands for
int pick_likeliest_knob_value(const KnobDistribution& knob_distribution, const Tokenizer& tokenizer) {
  const std::vector<double>& probabilities = knob_distribution.get_probabilities();
  const auto likeliest_place = std::max_element(probabilities.begin(), probabilities.end());
  const auto value_index = std::distance(probabilities.begin(), likeliest_place);
  const int first_category_row = knob_distribution.get_first_category_row();
  const int category_row = first_category_row + static_cast<int>(value_index);
  const std::string& knob_name = knob_distribution.get_knob_name();
  return tokenizer.find_knob_value(knob_name, category_row);
}

/// Writes a value into one hidden knob of a setting the model fills in: the knob is hidden no more, and it is the last
/// one filled so far.
///
///   filled_kernel_setting   the setting; written
///   knob_name               the hidden knob
///   knob_value              the value the model chose for it
///   knob_names              the knobs' names, in the order the setting gives their values
void fill_knob(FilledKernelSetting& filled_kernel_setting, const std::string& knob_name, int knob_value, const std::vector<std::string>& knob_names) {
  const KernelSetting& kernel_setting = filled_kernel_setting.get_kernel_setting();
  std::vector<int> knob_values = kernel_setting.get_knob_values();
  const std::size_t knob_index = find_knob_index(knob_names, knob_name);
  knob_values[knob_index] = knob_value;
  KernelSetting updated_kernel_setting;
  updated_kernel_setting.set_knob_values(knob_values);
  filled_kernel_setting.set_kernel_setting(updated_kernel_setting);

  const std::vector<std::string>& hidden_knob_names = filled_kernel_setting.get_hidden_knob_names();
  std::vector<std::string> still_hidden_knob_names;
  for (const std::string& hidden_knob_name : hidden_knob_names) {
    const bool is_filled = hidden_knob_name == knob_name;
    if (!is_filled) still_hidden_knob_names.push_back(hidden_knob_name);
  }
  filled_kernel_setting.set_hidden_knob_names(still_hidden_knob_names);
  filled_kernel_setting.add_filled_knob_name(knob_name);
}

/// Times each setting the model filled in and returns its TFLOP/s, in the same order: 0 for one that did not run,
/// whether it failed or ran too slow.
///
///   timing_worker             the worker that times the settings; a new one takes its place when a setting crashes
///   crashed_compiled_values   the copies that crashed, by their compiled knobs' values; a new crash is added
///   compiled_knob_places      where each compiled knob's value sits in a setting
///   filled_kernel_settings    the settings, every knob filled in
///   warmup_run_count          runs before the timed ones, not counted
///   timed_run_count           runs whose mean is a setting's time
std::vector<double> time_filled_kernel_settings(TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, const std::vector<FilledKernelSetting>& filled_kernel_settings, int warmup_run_count, int timed_run_count) {
  std::vector<double> setting_tflops;
  for (const FilledKernelSetting& filled_kernel_setting : filled_kernel_settings) {
    const KernelSetting& kernel_setting = filled_kernel_setting.get_kernel_setting();
    const KernelRunResult kernel_run_result = time_kernel_setting(timing_worker, crashed_compiled_values, compiled_knob_places, kernel_setting, warmup_run_count, timed_run_count);
    const bool ran = kernel_run_result.has_run();
    const double tflops = ran ? kernel_run_result.get_tflops() : 0.0;
    setting_tflops.push_back(tflops);
  }
  return setting_tflops;
}

/// Returns each setting's advantage within its group: its reward, its TFLOP/s over the FP8 peak, less the group's mean
/// reward. The advantage is not divided by the group's spread: the settings are timed with one run each, and in a
/// group whose settings run alike, dividing would turn the timing's noise into full-size pushes.
///
///   setting_tflops    each setting's TFLOP/s, a group's settings one after another
///   peak_fp8_tflops   the GPU's FP8 peak at its top SM clock
std::vector<float> make_grpo_advantages(const std::vector<double>& setting_tflops, double peak_fp8_tflops) {
  std::vector<float> grpo_advantages;
  const double group_size = static_cast<double>(grpo_group_settings);
  for (std::size_t group_start = 0; group_start < setting_tflops.size(); group_start += grpo_group_settings) {
    double reward_sum = 0.0;
    for (std::size_t group_index = 0; group_index < grpo_group_settings; ++group_index) {
      const double tflops = setting_tflops[group_start + group_index];
      reward_sum += tflops / peak_fp8_tflops;
    }
    const double mean_reward = reward_sum / group_size;
    for (std::size_t group_index = 0; group_index < grpo_group_settings; ++group_index) {
      const double tflops = setting_tflops[group_start + group_index];
      const double reward = tflops / peak_fp8_tflops;
      const double grpo_advantage = reward - mean_reward;
      grpo_advantages.push_back(static_cast<float>(grpo_advantage));
    }
  }
  return grpo_advantages;
}

/// Returns a GRPO step's rows laid out as the model reads them: for each setting, one row for each knob the model
/// filled in, as the setting stood when the model chose it, that knob and the ones filled after it still hidden, and
/// every field hidden. The loss is at that knob alone, scaled by the setting's advantage, so a choice in a setting
/// faster than its group's mean becomes likelier, and one in a slower setting less likely; the knobs the group was
/// given have no loss.
///
///   filled_kernel_settings   the step's settings, every knob filled in
///   grpo_advantages          each setting's advantage, as make_grpo_advantages gives it
///   tokenizer                dictionary.json's tokenizer
///   knob_names               the knobs' names, in the order the settings give their values
///   number_statistics        each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   row_count                how many rows the batch's buffers hold
TrainBatch make_grpo_batch(const std::vector<FilledKernelSetting>& filled_kernel_settings, const std::vector<float>& grpo_advantages, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::map<std::string, NumberStatistic>& number_statistics, std::size_t row_count) {
  const std::vector<std::string> field_names = tokenizer.list_field_names();
  const std::set<std::string> hidden_field_names(field_names.begin(), field_names.end());
  // Each setting's choices count together as one setting's, over the step's settings.
  const float setting_count = static_cast<float>(filled_kernel_settings.size());
  std::vector<std::vector<RowToken>> all_row_tokens;
  std::vector<std::vector<float>> all_loss_scales;
  for (std::size_t setting_index = 0; setting_index < filled_kernel_settings.size(); ++setting_index) {
    const FilledKernelSetting& filled_kernel_setting = filled_kernel_settings[setting_index];
    const KernelSetting& kernel_setting = filled_kernel_setting.get_kernel_setting();
    KernelSettingRow kernel_setting_row;
    kernel_setting_row.set_kernel_setting(kernel_setting);
    const std::vector<std::string>& filled_knob_names = filled_kernel_setting.get_filled_knob_names();
    const float grpo_advantage = grpo_advantages[setting_index];
    const float loss_scale = grpo_advantage / setting_count;
    for (std::size_t choice_index = 0; choice_index < filled_knob_names.size(); ++choice_index) {
      // When the model made this choice, the knob it chose and those it filled in after it were still hidden.
      const auto first_hidden_place = std::next(filled_knob_names.begin(), static_cast<std::ptrdiff_t>(choice_index));
      const std::set<std::string> hidden_knob_names(first_hidden_place, filled_knob_names.end());
      const std::vector<RowToken> row_tokens = tokenizer.convert_row_to_tokens(built_kernel_name, knob_names, kernel_setting_row, number_statistics, hidden_knob_names, hidden_field_names);
      const std::string& chosen_knob_name = filled_knob_names[choice_index];
      // A row's knobs come after the kernel's token.
      const std::size_t chosen_knob_index = find_knob_index(knob_names, chosen_knob_name);
      const std::size_t chosen_knob_place = 1 + chosen_knob_index;
      std::vector<float> loss_scales(row_tokens.size(), 0.0f);
      loss_scales[chosen_knob_place] = loss_scale;
      all_row_tokens.push_back(row_tokens);
      all_loss_scales.push_back(loss_scales);
    }
  }
  const std::size_t knob_count = knob_names.size();
  const std::size_t token_count = tokenizer.count_row_tokens(knob_count);
  return lay_out_train_batch(all_row_tokens, all_loss_scales, row_count, token_count);
}

/// Returns the percent of the FP8 peak the settings' mean TFLOP/s reaches.
///
///   setting_tflops    each setting's TFLOP/s; 0 for one that did not run
///   peak_fp8_tflops   the GPU's FP8 peak at its top SM clock
float compute_mean_peak_percent(const std::vector<double>& setting_tflops, double peak_fp8_tflops) {
  double tflops_sum = 0.0;
  for (const double tflops : setting_tflops) tflops_sum += tflops;
  const double setting_count = static_cast<double>(setting_tflops.size());
  const double mean_tflops = tflops_sum / setting_count;
  return convert_tflops_to_peak_percent(mean_tflops, peak_fp8_tflops);
}

/// Returns the percent of the FP8 peak a setting's TFLOP/s reaches.
///
///   tflops            the setting's TFLOP/s
///   peak_fp8_tflops   the GPU's FP8 peak at its top SM clock
float convert_tflops_to_peak_percent(double tflops, double peak_fp8_tflops) {
  return static_cast<float>(100.0 * tflops / peak_fp8_tflops);
}

/// Prints a GRPO step on a line of its own when it is a print_loss_every-th one: its number, its loss, how close to the
/// FP8 peak the settings the model filled in came on average, the gradients' norm before clipping, the learning rate
/// and how long the training step took, the timing aside.
///
///   train_step_result   what the step gave, as train_cost_model_step gives it
///   mean_peak_percent   the percent of the FP8 peak the step's settings reached, their mean
///   step_number         which step it was, counted from 1 over both stages
void print_grpo_step(const TrainStepResult& train_step_result, float mean_peak_percent, int step_number) {
  const bool is_printed = step_number % print_loss_every == 0;
  if (!is_printed) return;
  const float loss = train_step_result.get_loss();
  const float gradient_norm = train_step_result.get_gradient_norm();
  const float learning_rate = train_step_result.get_learning_rate();
  const double milliseconds = train_step_result.get_milliseconds();
  std::printf("grpo %6d | loss %.4f | settings at %.1f%% of the FP8 peak | norm %.4f | lr %.2e | %.2f ms\n", step_number, loss, mean_peak_percent, gradient_norm, learning_rate, milliseconds);
  // A pipe holds printed lines until its buffer fills; flushing shows each step as soon as it is trained.
  std::fflush(stdout);
}

/// Measures the model at the validation shapes: for each, the model fills in every knob but the sizes, the likeliest
/// value each time, and the setting is timed with care. Returns how close to the FP8 peak those settings come.
///
///   validation_shapes         the shapes, as make_validation_shapes gives them
///   stand_in_kernel_setting   a data set setting, whose values stand in for the knobs until the model fills them in
///   tokenizer                 dictionary.json's tokenizer
///   knob_names                the knobs' names, in the order the settings give their values
///   fillable_knob_names       the knobs the model fills in: every knob but the sizes
///   number_statistics         each number's mean and spread, as the tokenizer's make_number_statistics gives them
///   cost_model_parameters     the model's parameters
///   activations               buffers for batch_settings rows; written
///   workspace                 the buffers the forward shares
///   timing_worker             the worker that times the settings; a new one takes its place when a setting crashes
///   crashed_compiled_values   the copies that crashed, by their compiled knobs' values; a new crash is added
///   compiled_knob_places      where each compiled knob's value sits in a setting
///   peak_fp8_tflops           the GPU's FP8 peak at its top SM clock
ValidationResult run_validation(const std::vector<std::vector<int>>& validation_shapes, const KernelSetting& stand_in_kernel_setting, const Tokenizer& tokenizer, const std::vector<std::string>& knob_names, const std::vector<std::string>& fillable_knob_names, const std::map<std::string, NumberStatistic>& number_statistics, const CostModelParameters& cost_model_parameters, const CostModelActivations& activations, const CostModelWorkspace& workspace, TimingWorker& timing_worker, std::set<std::vector<int>>& crashed_compiled_values, const std::vector<std::size_t>& compiled_knob_places, double peak_fp8_tflops) {
  std::vector<FilledKernelSetting> validation_kernel_settings;
  for (const std::vector<int>& validation_shape : validation_shapes) {
    const KernelSetting kernel_setting = stand_in_kernel_setting.make_setting_at_shape(knob_names, validation_shape);
    FilledKernelSetting filled_kernel_setting;
    filled_kernel_setting.set_kernel_setting(kernel_setting);
    filled_kernel_setting.set_hidden_knob_names(fillable_knob_names);
    validation_kernel_settings.push_back(filled_kernel_setting);
  }
  fill_knobs_by_likeliest_values(validation_kernel_settings, tokenizer, knob_names, number_statistics, cost_model_parameters, activations, workspace);
  const std::vector<double> setting_tflops = time_filled_kernel_settings(timing_worker, crashed_compiled_values, compiled_knob_places, validation_kernel_settings, validation_warmup_run_count, validation_timed_run_count);
  const float picked_peak_percent = compute_mean_peak_percent(setting_tflops, peak_fp8_tflops);
  ValidationResult validation_result;
  validation_result.set_picked_peak_percent(picked_peak_percent);
  return validation_result;
}

/// Prints a validation on a line of its own: the step it came after, and how close to the FP8 peak the settings the
/// model filled in for the validation shapes came, their mean.
///
///   validation_result   what the validation gave, as run_validation gives it
///   step_number         the last step trained before it, counted from 1 over both stages
void print_validation_result(const ValidationResult& validation_result, int step_number) {
  const float picked_peak_percent = validation_result.get_picked_peak_percent();
  std::printf("val      step %6d | pick %.1f%% of the FP8 peak, the mean over %zu shapes never trained on\n", step_number, picked_peak_percent, validation_shape_count);
  std::fflush(stdout);
}

/// Saves the model to its folder: model.safetensors, config.json and a copy of dictionary.json. Each file is written
/// under another name first and renamed when whole, so a run stopped during a save leaves the last whole file.
///
///   cost_model_parameters   the model's parameters
///   model_config_json       config.json, as make_model_config gives it
///   model_folder            the folder to save to, as make_model_folder gives it
///   step_number             the last step trained before the save
void save_cost_model(const CostModelParameters& cost_model_parameters, const nlohmann::ordered_json& model_config_json, const std::string& model_folder, int step_number) {
  std::filesystem::create_directories(model_folder);
  const std::vector<Tensor> tensors = list_tensors(cost_model_parameters);
  const std::vector<CostModelBlockParameters>& blocks = cost_model_parameters.get_blocks();
  const std::size_t saved_block_count = blocks.size();
  const std::vector<std::string> tensor_names = list_tensor_names(saved_block_count);
  const std::string model_path = model_folder + "/" + model_file_name;
  write_safetensors(tensors, tensor_names, model_path);
  const std::string config_path = model_folder + "/" + model_config_file_name;
  write_model_config(model_config_json, step_number, config_path);
  const std::string dictionary_copy_path = model_folder + "/" + dictionary_file_name;
  copy_dictionary(dictionary_copy_path);
}

/// Returns the name of every one of the model's tensors, in list_tensors' order.
///
///   saved_block_count   how many blocks the model has
std::vector<std::string> list_tensor_names(std::size_t saved_block_count) {
  std::vector<std::string> tensor_names;
  for (const char* embedding_tensor_name : embedding_tensor_names) tensor_names.push_back(embedding_tensor_name);
  for (std::size_t block_index = 0; block_index < saved_block_count; ++block_index) {
    const std::string block_index_text = std::to_string(block_index);
    const std::string block_name = block_name_prefix + block_index_text + ".";
    for (const char* block_tensor_name : block_tensor_names) tensor_names.push_back(block_name + block_tensor_name);
  }
  for (const char* head_tensor_name : head_tensor_names) tensor_names.push_back(head_tensor_name);
  return tensor_names;
}

/// Writes the tensors into one safetensors file: the header's length, the header, then each tensor's values in the
/// same order.
///
///   tensors        the model's tensors, as list_tensors gives them
///   tensor_names   their names, in the same order
///   path           the file to write
void write_safetensors(const std::vector<Tensor>& tensors, const std::vector<std::string>& tensor_names, const std::string& path) {
  const std::string header = make_safetensors_header(tensors, tensor_names);
  const std::string unfinished_path = path + unfinished_extension;
  std::ofstream model_file(unfinished_path, std::ios::binary);
  if (!model_file) throw Error(error_message::cannot_open, unfinished_path);
  // The format's length is little-endian, as the CPU writes it.
  const std::uint64_t header_size = header.size();
  write_number(model_file, header_size);
  const char* header_data = header.data();
  const std::streamsize header_byte_count = static_cast<std::streamsize>(header_size);
  model_file.write(header_data, header_byte_count);
  for (const Tensor& tensor : tensors) write_tensor_values(model_file, tensor);
  model_file.close();
  if (!model_file) throw Error(error_message::cannot_open, unfinished_path);
  std::filesystem::rename(unfinished_path, path);
}

/// Returns the safetensors header: each tensor's dtype, shape and byte range by its name, the ranges one after another
/// from 0, padded with spaces to a multiple of safetensors_alignment.
///
///   tensors        the model's tensors, as list_tensors gives them
///   tensor_names   their names, in the same order
std::string make_safetensors_header(const std::vector<Tensor>& tensors, const std::vector<std::string>& tensor_names) {
  nlohmann::ordered_json header_json;
  nlohmann::ordered_json metadata_json;
  metadata_json[safetensors_format_key] = safetensors_pytorch_text;
  header_json[safetensors_metadata_key] = metadata_json;
  std::size_t start_offset = 0;
  for (std::size_t tensor_index = 0; tensor_index < tensors.size(); ++tensor_index) {
    const Tensor& tensor = tensors[tensor_index];
    const std::string& tensor_name = tensor_names[tensor_index];
    const DType dtype = tensor.dtype();
    const char* dtype_text = make_safetensors_dtype_text(dtype);
    const Shape& shape = tensor.shape();
    const std::size_t value_count = tensor.numel();
    const std::size_t element_size = tensor.element_size();
    const std::size_t end_offset = start_offset + value_count * element_size;
    const std::vector<std::size_t> data_offsets = {start_offset, end_offset};
    nlohmann::ordered_json tensor_json;
    tensor_json[safetensors_dtype_key] = dtype_text;
    tensor_json[safetensors_shape_key] = shape;
    tensor_json[safetensors_data_offsets_key] = data_offsets;
    header_json[tensor_name] = tensor_json;
    start_offset = end_offset;
  }
  std::string header = header_json.dump();
  const std::size_t padding = (safetensors_alignment - header.size() % safetensors_alignment) % safetensors_alignment;
  header.append(padding, ' ');
  return header;
}

/// Returns the safetensors format's name for a tensor's dtype.
///
///   dtype   the tensor's dtype
const char* make_safetensors_dtype_text(DType dtype) {
  switch (dtype) {
    case DType::Float32: return safetensors_float32_text;
    case DType::Float16: return safetensors_float16_text;
    case DType::BFloat16: return safetensors_bfloat16_text;
    case DType::Int32: return safetensors_int32_text;
    case DType::E4M3: return safetensors_e4m3_text;
  }
  throw Error(error_message::unknown_value, safetensors_dtype_key);
}

/// Writes one 64-bit number, in the CPU's byte order.
///
///   model_file   the file being saved
///   number       the number to write
void write_number(std::ofstream& model_file, std::uint64_t number) {
  const char* number_bytes = reinterpret_cast<const char*>(&number);
  model_file.write(number_bytes, sizeof(number));
}

/// Writes one tensor's values as they are on the GPU.
///
///   model_file   the file being saved
///   tensor       one of the model's tensors
void write_tensor_values(std::ofstream& model_file, const Tensor& tensor) {
  const std::size_t value_count = tensor.numel();
  const std::size_t element_size = tensor.element_size();
  const std::size_t byte_count = value_count * element_size;
  std::vector<char> values(byte_count);
  char* values_data = values.data();
  const void* tensor_data = tensor.data_ptr();
  const cudaError_t copy_result = cudaMemcpy(values_data, tensor_data, byte_count, cudaMemcpyDeviceToHost);
  check_cuda(copy_result, cuda_copy_name);
  const std::streamsize stream_byte_count = static_cast<std::streamsize>(byte_count);
  model_file.write(values_data, stream_byte_count);
}

/// Writes config.json with the step the save comes after.
///
///   model_config_json   config.json, as make_model_config gives it
///   step_number         the last step trained before the save
///   path                the file to write
void write_model_config(const nlohmann::ordered_json& model_config_json, int step_number, const std::string& path) {
  nlohmann::ordered_json saved_config_json = model_config_json;
  saved_config_json[model_step_key] = step_number;
  const std::string config_text = saved_config_json.dump(model_config_indent);
  const std::string unfinished_path = path + unfinished_extension;
  std::ofstream config_file(unfinished_path);
  if (!config_file) throw Error(error_message::cannot_open, unfinished_path);
  config_file << config_text << "\n";
  config_file.close();
  if (!config_file) throw Error(error_message::cannot_open, unfinished_path);
  std::filesystem::rename(unfinished_path, path);
}

/// Copies dictionary.json beside the model, so the folder holds the tokens the model was trained on.
///
///   path   the copy to write
void copy_dictionary(const std::string& path) {
  const std::string unfinished_path = path + unfinished_extension;
  std::filesystem::copy_file(default_dictionary_path, unfinished_path, std::filesystem::copy_options::overwrite_existing);
  std::filesystem::rename(unfinished_path, path);
}

/// Prints that the model was saved, and after which step.
///
///   model_folder   the folder it was saved to
///   step_number    the last step trained before the save
void print_saved_model(const std::string& model_folder, int step_number) {
  const char* model_text = model_folder.c_str();
  std::printf("saved    %s after step %d\n", model_text, step_number);
  std::fflush(stdout);
}

}  // namespace tuner
