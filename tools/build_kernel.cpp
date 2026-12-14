// build_kernel.cpp: the program that builds the tuner's program for one kernel, on the CPU, using every core at once.
//
// It writes the kernel's copy file and its flags into its folder, compiles the copy file once
// for every combination of the kernel's compiled knobs' values in data_set_config.json, each into its own object file
// with its log beside it, then links them all with the tuner's main file into one program. It runs from the repository's
// root.
//
// The kernel's flags say which kernel it is, all from kernels_build_config.json: the kernel's file and its run file,
// put in front of the source (nvcc -include), and the names of its entry function and its entry structure, as macros
// (-DKERNEL_FUNCTION=attention_output_8bit_entry). Every build and the link read them from the same file
// (nvcc --options-file).
//
// A compiled knob is a template parameter of the kernel, so each value needs its own build: each nvcc command passes
// each compiled knob as a macro of its own, KNOB_ and the knob's name in capitals (-DKNOB_ROW_GROUPS=2). Launched
// knobs are not in it. KernelObjectFile's run_commands_in_parallel runs the commands with one on each core at a
// time: when a command finishes, its core takes the next one not yet started.
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../tuner/config.h"
#include "../tuner/structures/build/CompiledKnob.h"
#include "../tuner/structures/Enums.h"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/KernelObjectFile.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/run/KernelRunResult.h"

namespace tuner {

// The copy file's text before and after the kernel's compiled knobs' macros, which go between them in
// kernels_build_config.json's order. It includes nothing itself: each build puts the kernel's file and its run file in
// front of it (the kernel's flags), which give add_kernel_copy, and passes the knobs' values as KNOB_ macros. Setting
// is_added when the program starts, before main runs, adds the copy to kernel_copies(); the unnamed namespace keeps
// is_added private to its object file, so the many copies linked together do not clash.
constexpr const char* kernel_copy_source_start = R"(namespace tuner {
namespace {
const bool is_added = add_kernel_copy<)";
constexpr const char* kernel_copy_source_end = R"(>();
}  // namespace
}  // namespace tuner
)";

std::string write_kernel_copy_source(const KernelBuildConfig& kernel_build_config, const std::string& build_folder = default_build_folder);
std::string write_kernel_flags(const KernelBuildConfig& kernel_build_config, const std::string& build_folder = default_build_folder);
std::string make_run_path(const std::string& kernel_name);
std::vector<KernelObjectFile> build_kernel(const KernelBuildConfig& kernel_build_config, const std::string& source_path, const std::string& kernel_flags_path, const std::string& build_folder = default_build_folder);
std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values);
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& kernel_flags_path, const std::string& object_path, const std::string& log_path);
std::string make_nvcc_flags();
std::string make_knob_macro_name(const std::string& knob_name);
std::vector<KernelObjectFile> select_built_kernel_object_files(const std::vector<KernelObjectFile>& kernel_object_files);
std::string link_objects_into_program(const KernelBuildConfig& kernel_build_config, const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& kernel_flags_path, const std::string& main_path, const std::string& build_folder = default_build_folder);
void write_object_list(const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& object_list_path);
std::string make_link_command(const std::string& kernel_flags_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::string source_path = write_kernel_copy_source(kernel_build_config);
    const std::string kernel_flags_path = write_kernel_flags(kernel_build_config);
    const std::vector<KernelObjectFile> kernel_object_files = build_kernel(kernel_build_config, source_path, kernel_flags_path);
    const std::vector<KernelObjectFile> built_kernel_object_files = select_built_kernel_object_files(kernel_object_files);
    const std::size_t copy_count = kernel_object_files.size();
    const std::size_t built_count = built_kernel_object_files.size();
    const std::size_t failed_count = copy_count - built_count;
    std::printf("%zu copies built, %zu failed\n", built_count, failed_count);

    const std::string program_path = link_objects_into_program(kernel_build_config, built_kernel_object_files, kernel_flags_path, tune_main_path);
    const char* program_text = program_path.c_str();
    std::printf("program: %s\n", program_text);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Writes the kernel's copy file into its folder, with its compiled knobs' macros in kernels_build_config.json's order,
/// and returns its path.
///
///   kernel_build_config   the kernel, for its name and its compiled knobs
///   build_folder          where the kernel's folder goes; default_build_folder when not given
///
///   example line -> const bool is_added = add_kernel_copy<KNOB_ROW_GROUPS, KNOB_COLUMNS, KNOB_STAGES, KNOB_CLUSTER,
///       KNOB_PRODUCER_REGISTERS, KNOB_IN_FLIGHT, KNOB_PROMOTION_STEPS>();
std::string write_kernel_copy_source(const KernelBuildConfig& kernel_build_config, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  std::filesystem::create_directories(kernel_folder);
  const std::string source_path = kernel_folder + "/" + copy_source_file_name;
  std::ofstream source_file(source_path);
  if (!source_file) throw Error(error_message::cannot_open, source_path);

  const std::vector<std::string> compiled_knob_names = CompiledKnob::get_compiled_knob_names(kernel_build_config);
  source_file << kernel_copy_source_start;
  for (std::size_t knob_index = 0; knob_index < compiled_knob_names.size(); ++knob_index) {
    const std::string separator = knob_index == 0 ? "" : ", ";
    const std::string& knob_name = compiled_knob_names[knob_index];
    const std::string macro_name = make_knob_macro_name(knob_name);
    source_file << separator << macro_name;
  }
  source_file << kernel_copy_source_end;
  return source_path;
}

/// Writes the flags that say which kernel it is into the kernel's folder, for every build and the link to read, and
/// returns the file's path.
///
///   kernel_build_config   the kernel, for its name, its file, its run file and its entry's names
///   build_folder          where the kernel's folder goes; default_build_folder when not given
///
///   example file -> -DKERNEL_FUNCTION=attention_output_8bit_entry -DKERNEL_ENTRY=AttentionOutput8bitEntry
///       -include target/attention_output_8bit_baseline.cuh
///       -include tuner/kernel_runs/attention_output_8bit_baseline_run.cuh
std::string write_kernel_flags(const KernelBuildConfig& kernel_build_config, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  std::filesystem::create_directories(kernel_folder);
  const std::string kernel_flags_path = kernel_folder + "/" + kernel_flags_file_name;
  std::ofstream kernel_flags_file(kernel_flags_path);
  if (!kernel_flags_file) throw Error(error_message::cannot_open, kernel_flags_path);

  const std::string& function = kernel_build_config.get_function();
  const std::string& entry = kernel_build_config.get_entry();
  const std::string& file = kernel_build_config.get_file();
  const std::string run_path = make_run_path(kernel_name);
  kernel_flags_file << define_flag << kernel_function_macro << '=' << function << ' ';
  kernel_flags_file << define_flag << kernel_entry_macro << '=' << entry << ' ';
  // The kernel's file goes in first: the run file uses the entry it holds.
  kernel_flags_file << pre_include_flag << ' ' << file << ' ' << pre_include_flag << ' ' << run_path << '\n';
  return kernel_flags_path;
}

/// Returns the path of the kernel's run file, made from its name.
///
///   kernel_name   the kernel's name in kernels_build_config.json
///
///   example output -> tuner/kernel_runs/attention_output_8bit_baseline_run.cuh
std::string make_run_path(const std::string& kernel_name) {
  const std::string folder_path = kernel_runs_folder;
  return folder_path + "/" + kernel_name + run_file_suffix;
}

/// Compiles the source once for every combination of the kernel's compiled knobs, all at once, each into its own object
/// file with its log beside it, and returns every copy with how its build ended.
///
///   kernel_build_config   the kernel, for its name and its knobs
///   source_path           the kernel's copy file, which nvcc compiles
///   kernel_flags_path     the kernel's flags, as write_kernel_flags writes them
///   build_folder          where the kernel's folder of object files goes; default_build_folder when not given
std::vector<KernelObjectFile> build_kernel(const KernelBuildConfig& kernel_build_config, const std::string& source_path, const std::string& kernel_flags_path, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  std::filesystem::create_directories(kernel_folder);

  const std::vector<CompiledKnob> compiled_knobs = CompiledKnob::get_compiled_knobs(kernel_build_config);
  const std::vector<std::vector<int>> compiled_combinations = CompiledKnob::get_compiled_combinations(compiled_knobs);
  std::vector<KernelObjectFile> kernel_object_files;
  for (const std::vector<int>& compiled_values : compiled_combinations) {
    const std::string file_stem = make_file_stem_from_compiled_values(compiled_values);
    const std::string object_path = kernel_folder + "/" + file_stem + object_extension;
    const std::string log_path = kernel_folder + "/" + file_stem + log_extension;
    const std::string command = build_command(compiled_knobs, compiled_values, source_path, kernel_flags_path, object_path, log_path);
    KernelObjectFile kernel_object_file;
    kernel_object_file.set_compiled_values(compiled_values);
    kernel_object_file.set_path(object_path);
    kernel_object_file.set_command(command);
    kernel_object_files.push_back(kernel_object_file);
  }

  const std::vector<std::string> commands = KernelObjectFile::get_all_commands(kernel_object_files);
  const std::vector<int> exit_codes = KernelObjectFile::run_commands_in_parallel(commands);
  // A copy nvcc could not build is kept, marked compile_failed: the model learns from it which settings cannot be
  // built. A copy that built keeps not_run until it is timed.
  for (std::size_t index = 0; index < kernel_object_files.size(); ++index) {
    const bool built = exit_codes[index] == 0;
    if (built) continue;
    KernelRunResult kernel_run_result;
    kernel_run_result.set_status(RunStatus::compile_failed);
    KernelObjectFile& kernel_object_file = kernel_object_files[index];
    kernel_object_file.set_kernel_run_result(kernel_run_result);
  }
  return kernel_object_files;
}

/// Returns the file name, without its extension, that a copy's object file and log share: its compiled knobs' values
/// joined by "_".
///
///   compiled_values   one value for each compiled knob
///
///   example output -> 2_128_4_2_168_3_8
std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values) {
  std::string file_stem;
  for (std::size_t index = 0; index < compiled_values.size(); ++index) {
    const std::string separator = index == 0 ? "" : "_";
    const int compiled_value = compiled_values[index];
    const std::string value_text = std::to_string(compiled_value);
    file_stem += separator + value_text;
  }
  return file_stem;
}

/// Returns the nvcc command that compiles the source into an object file at the compiled knobs' values, and writes what
/// nvcc prints into a log.
///
///   compiled_knobs      the kernel's compiled knobs, for their names
///   compiled_values     one value for each compiled knob, in the same order
///   source_path         the file nvcc compiles
///   kernel_flags_path   the kernel's flags, as write_kernel_flags writes them
///   object_path         where nvcc writes the object file
///   log_path            where what nvcc prints goes
///
///   example output -> nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -c -DKNOB_ROW_GROUPS=2
///       -DKNOB_COLUMNS=128 -DKNOB_STAGES=4 -DKNOB_CLUSTER=2 -DKNOB_PRODUCER_REGISTERS=168 -DKNOB_IN_FLIGHT=3
///       -DKNOB_PROMOTION_STEPS=8 --options-file build/attention_output_8bit_baseline/kernel_flags.txt
///       build/attention_output_8bit_baseline/kernel_copy.cu -o build/attention_output_8bit_baseline/2_128_4_2_168_3_8.o
///       > build/attention_output_8bit_baseline/2_128_4_2_168_3_8.log 2>&1
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& kernel_flags_path, const std::string& object_path, const std::string& log_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << compile_only_flag;
  for (std::size_t knob_index = 0; knob_index < compiled_knobs.size(); ++knob_index) {
    const CompiledKnob& compiled_knob = compiled_knobs[knob_index];
    const std::string& knob_name = compiled_knob.get_name();
    const std::string macro_name = make_knob_macro_name(knob_name);
    const int knob_value = compiled_values[knob_index];
    command << ' ' << define_flag << macro_name << '=' << knob_value;
  }
  command << ' ' << options_file_flag << ' ' << kernel_flags_path << ' ' << source_path << ' ' << output_flag << ' ' << object_path;
  command << ' ' << output_redirect << ' ' << log_path << ' ' << errors_to_output_redirect;
  return command.str();
}

/// Returns the flags every build uses, made from config.h's build settings: -O3 -std=c++17 -gencode
/// arch=compute_90a,code=sm_90a.
std::string make_nvcc_flags() {
  std::ostringstream flags;
  flags << optimization_flag << optimization_level << ' ' << standard_flag << cpp_standard << ' ' << gencode_flag
        << ' ' << virtual_architecture_prefix << gpu_architecture << ',' << real_architecture_prefix
        << gpu_architecture;
  return flags.str();
}

/// Returns the macro a compiled knob is passed as: "row_groups" gives "KNOB_ROW_GROUPS".
///
///   knob_name   the knob's name as kernels_build_config.json writes it
std::string make_knob_macro_name(const std::string& knob_name) {
  std::string macro_name = knob_macro_prefix;
  for (const char letter : knob_name) {
    // std::toupper takes the letter as an unsigned char and gives back an int.
    const unsigned char letter_code = static_cast<unsigned char>(letter);
    const int capital_code = std::toupper(letter_code);
    macro_name += static_cast<char>(capital_code);
  }
  return macro_name;
}

/// Returns the copies whose build succeeded, the only ones with an object file to link.
///
///   kernel_object_files   every copy build_kernel returned, failed builds included
std::vector<KernelObjectFile> select_built_kernel_object_files(const std::vector<KernelObjectFile>& kernel_object_files) {
  std::vector<KernelObjectFile> built_kernel_object_files;
  for (const KernelObjectFile& kernel_object_file : kernel_object_files) {
    const KernelRunResult& kernel_run_result = kernel_object_file.get_kernel_run_result();
    const RunStatus status = kernel_run_result.get_status();
    const bool failed = status == RunStatus::compile_failed;
    if (failed) continue;
    built_kernel_object_files.push_back(kernel_object_file);
  }
  return built_kernel_object_files;
}

/// Compiles the tuner's main file and links it with every built copy into the program that tunes the kernel, and
/// returns the program's path. The program is named for the kernel and sits beside its object files.
///
///   kernel_build_config         the kernel, for its name
///   built_kernel_object_files   the copies whose build succeeded, as select_built_kernel_object_files returns them
///   kernel_flags_path           the kernel's flags, as write_kernel_flags writes them
///   main_path                   the file with the program's main
///   build_folder                where the kernel's folder of object files is; default_build_folder when not given
std::string link_objects_into_program(const KernelBuildConfig& kernel_build_config, const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& kernel_flags_path, const std::string& main_path, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  const std::string object_list_path = kernel_folder + "/" + object_list_file_name;
  const std::string program_path = kernel_folder + "/" + kernel_name;
  write_object_list(built_kernel_object_files, object_list_path);
  const std::string command = make_link_command(kernel_flags_path, main_path, object_list_path, program_path);
  const char* command_text = command.c_str();
  const int exit_code = std::system(command_text);
  if (exit_code != 0) throw Error(error_message::command_failed, command);
  return program_path;
}

/// Writes the copies' object file paths into a file, one on each line, for nvcc to read during the link.
///
///   built_kernel_object_files   the copies to link
///   object_list_path            where to write the list
void write_object_list(const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& object_list_path) {
  std::ofstream object_list(object_list_path);
  if (!object_list) throw Error(error_message::cannot_open, object_list_path);
  // Each object file is named on its own, not packed into a library: the linker would leave out of a library any
  // object file nothing calls, and these copies are only reached through the table they add themselves to.
  for (const KernelObjectFile& kernel_object_file : built_kernel_object_files) {
    const std::string& object_path = kernel_object_file.get_path();
    object_list << object_path << '\n';
  }
}

/// Returns the nvcc command that compiles the main file, with the kernel's flags, and links it with the object files
/// the list names into one program.
///
///   kernel_flags_path   the kernel's flags, which say which kernel the main file tunes
///   main_path           the file with the program's main
///   object_list_path    the file that lists the object files, as write_object_list writes it
///   program_path        where nvcc writes the program
///
///   example output -> nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a --options-file
///       build/attention_output_8bit_baseline/kernel_flags.txt tools/train_cost_model.cu --options-file
///       build/attention_output_8bit_baseline/objects.txt -o build/attention_output_8bit_baseline/attention_output_8bit_baseline
std::string make_link_command(const std::string& kernel_flags_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << options_file_flag << ' ' << kernel_flags_path << ' ' << main_path;
  command << ' ' << options_file_flag << ' ' << object_list_path;
  command << ' ' << output_flag << ' ' << program_path;
  return command.str();
}

}  // namespace tuner
