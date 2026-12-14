// build_kernel.cpp: the program that builds the tuner's program for one kernel, on the CPU, using every core at once.
// It compiles the kernel once for each combination of its compiled knobs' values that build_mode asks for (every
// combination, or those the data set's settings use), each into its own object file with its log beside it, then links
// them all with the tuner's main file into one program. It runs from the repository's root; with build_mode data_set,
// after the data set is written.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../tuner/config.h"
#include "../tuner/structures/build/BuildMachine.h"
#include "../tuner/structures/build/CompiledKnob.h"
#include "../tuner/structures/Enums.h"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/KernelCopyBuildResult.h"
#include "../tuner/structures/build/KernelObjectFile.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/run/KernelRunResult.h"
#include "../tuner/structures/run/KernelSetting.h"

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
// The seconds in an hour and in a minute, to print a duration as hours, minutes and seconds.
constexpr long long seconds_per_hour = 3600;
constexpr long long seconds_per_minute = 60;

void print_build_machine(const BuildMachine& build_machine);
std::string write_kernel_copy_source(const KernelBuildConfig& kernel_build_config, const std::string& build_folder = default_build_folder);
std::string write_kernel_flags(const KernelBuildConfig& kernel_build_config, const std::string& build_folder = default_build_folder);
std::string make_run_path(const std::string& kernel_name);
std::vector<std::vector<int>> make_compiled_combinations(const KernelBuildConfig& kernel_build_config, const std::string& settings_path);
std::vector<std::vector<int>> group_compiled_combinations(const KernelBuildConfig& kernel_build_config, const std::string& settings_path);
std::vector<std::size_t> find_compiled_knob_places(const KernelBuildConfig& kernel_build_config, const std::string& settings_path);
std::vector<KernelObjectFile> build_kernel(const KernelBuildConfig& kernel_build_config, const std::vector<std::vector<int>>& compiled_combinations, const std::string& source_path, const std::string& kernel_flags_path, const std::string& build_folder = default_build_folder);
void print_build_start(const std::string& kernel_name, std::size_t copy_count, std::size_t combination_count, std::size_t worker_count);
void print_kernel_copy_build_result(const KernelCopyBuildResult& kernel_copy_build_result, const std::string& file_stem);
std::string make_duration_text(double seconds);
std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values);
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& kernel_flags_path, const std::string& object_path, const std::string& log_path);
std::string make_nvcc_flags();
std::string make_knob_macro_name(const std::string& knob_name);
std::vector<KernelObjectFile> select_built_kernel_object_files(const std::vector<KernelObjectFile>& kernel_object_files);
double compute_mean_build_seconds(const std::vector<KernelObjectFile>& kernel_object_files);
double measure_seconds_since(std::chrono::steady_clock::time_point start_time);
std::string link_objects_into_program(const KernelBuildConfig& kernel_build_config, const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& kernel_flags_path, const std::string& main_path, const std::string& build_folder = default_build_folder);
void write_object_list(const std::vector<KernelObjectFile>& built_kernel_object_files, const std::string& object_list_path);
std::string make_link_command(const std::string& kernel_flags_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path);

}  // namespace tuner

int main() {
  using namespace tuner;
  // Each line goes out as soon as it is printed, also when the output goes to a file, so the build can be followed
  // while it runs.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    // What the machine has decides how long the build takes, so it is printed before anything is built.
    const BuildMachine build_machine = BuildMachine::read_build_machine();
    print_build_machine(build_machine);

    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::string source_path = write_kernel_copy_source(kernel_build_config);
    const std::string kernel_flags_path = write_kernel_flags(kernel_build_config);
    const std::string settings_path = KernelSetting::make_settings_path(built_kernel_name);
    const std::vector<std::vector<int>> compiled_combinations = make_compiled_combinations(kernel_build_config, settings_path);
    const std::vector<KernelObjectFile> kernel_object_files = build_kernel(kernel_build_config, compiled_combinations, source_path, kernel_flags_path);
    const std::vector<KernelObjectFile> built_kernel_object_files = select_built_kernel_object_files(kernel_object_files);
    const std::size_t copy_count = kernel_object_files.size();
    const std::size_t built_count = built_kernel_object_files.size();
    const std::size_t failed_count = copy_count - built_count;
    const double mean_build_seconds = compute_mean_build_seconds(kernel_object_files);
    std::printf("%zu copies built, %zu failed; a copy took %.1f s to build on average\n", built_count, failed_count, mean_build_seconds);

    std::printf("linking the program\n");
    const std::chrono::steady_clock::time_point link_start_time = std::chrono::steady_clock::now();
    const std::string program_path = link_objects_into_program(kernel_build_config, built_kernel_object_files, kernel_flags_path, tune_main_path);
    const double link_seconds = measure_seconds_since(link_start_time);
    const char* program_text = program_path.c_str();
    std::printf("program: %s, linked in %.1f s\n", program_text, link_seconds);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Prints the machine the build runs on: its CPU, its memory, the free space on its disk and its nvcc.
///
///   build_machine   the machine, as BuildMachine::read_build_machine reads it
void print_build_machine(const BuildMachine& build_machine) {
  const std::string& cpu_model = build_machine.get_cpu_model();
  const char* cpu_model_text = cpu_model.empty() ? "unknown" : cpu_model.c_str();
  const std::size_t cpu_core_count = build_machine.get_cpu_core_count();
  const std::size_t cpu_thread_count = build_machine.get_cpu_thread_count();
  const double memory_gigabytes = build_machine.get_memory_gigabytes();
  const double available_memory_gigabytes = build_machine.get_available_memory_gigabytes();
  const double free_disk_gigabytes = build_machine.get_free_disk_gigabytes();
  const std::string& nvcc_version = build_machine.get_nvcc_version();
  // Without nvcc every copy fails, so its absence is said plainly here, before the build starts.
  const char* nvcc_version_text = nvcc_version.empty() ? "not found" : nvcc_version.c_str();
  std::printf("build machine\n");
  std::printf("  cpu:    %s\n", cpu_model_text);
  std::printf("  cores:  %zu physical, %zu threads\n", cpu_core_count, cpu_thread_count);
  std::printf("  memory: %.1f GB, %.1f GB free\n", memory_gigabytes, available_memory_gigabytes);
  std::printf("  disk:   %.1f GB free\n", free_disk_gigabytes);
  std::printf("  nvcc:   %s\n", nvcc_version_text);
}

/// Writes the kernel's copy file into its folder, with its compiled knobs' macros in kernels_build_config.json's order,
/// and returns its path.
///
///   kernel_build_config   the kernel, for its name and its compiled knobs
///   build_folder          where the kernel's folder goes; default_build_folder when not given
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
  // The flags say which kernel it is, all from kernels_build_config.json: the kernel's file and its run file, put in
  // front of the source, and the names of its entry function and its entry structure, as macros. Every build and the
  // link read them from this one file.
  kernel_flags_file << define_flag << kernel_function_macro << '=' << function << ' ';
  kernel_flags_file << define_flag << kernel_entry_macro << '=' << entry << ' ';
  // The kernel's file goes in first: the run file uses the entry it holds.
  kernel_flags_file << pre_include_flag << ' ' << file << ' ' << pre_include_flag << ' ' << run_path << '\n';
  return kernel_flags_path;
}

/// Returns the path of the kernel's run file, made from its name.
///
///   kernel_name   the kernel's name in kernels_build_config.json
std::string make_run_path(const std::string& kernel_name) {
  const std::string folder_path = kernel_runs_folder;
  return folder_path + "/" + kernel_name + run_file_suffix;
}

/// Returns the combinations of the compiled knobs' values to build, one copy each, as build_mode asks: every
/// combination, or only those the data set's settings use.
///
///   kernel_build_config   the kernel, for its compiled knobs
///   settings_path         the kernel's data set, as write_data_set writes it; read only with build_mode data_set
std::vector<std::vector<int>> make_compiled_combinations(const KernelBuildConfig& kernel_build_config, const std::string& settings_path) {
  // Every combination makes a program that runs any data set, so a new data set needs no new build.
  if (build_mode == BuildMode::all) {
    const std::vector<CompiledKnob> compiled_knobs = CompiledKnob::get_compiled_knobs(kernel_build_config);
    return CompiledKnob::get_compiled_combinations(compiled_knobs);
  }
  return group_compiled_combinations(kernel_build_config, settings_path);
}

/// Returns the combinations of the compiled knobs' values the data set's settings use, each once: the settings grouped
/// by their compiled knobs' values, one combination for each group. Each is one copy to build, and every setting in its
/// group runs on that copy.
///
///   kernel_build_config   the kernel, for its compiled knobs
///   settings_path         the kernel's data set, as write_data_set writes it
std::vector<std::vector<int>> group_compiled_combinations(const KernelBuildConfig& kernel_build_config, const std::string& settings_path) {
  const std::vector<std::size_t> compiled_knob_places = find_compiled_knob_places(kernel_build_config, settings_path);
  // A set keeps each combination once, however many settings use it.
  std::set<std::vector<int>> compiled_combinations;
  std::ifstream settings_file = KernelSetting::open_settings_file(settings_path);
  std::string line;
  while (std::getline(settings_file, line)) {
    const KernelSetting kernel_setting = KernelSetting::read_kernel_setting(line);
    const std::vector<int>& knob_values = kernel_setting.get_knob_values();
    std::vector<int> compiled_values;
    for (const std::size_t compiled_knob_place : compiled_knob_places) {
      const int compiled_value = knob_values[compiled_knob_place];
      compiled_values.push_back(compiled_value);
    }
    compiled_combinations.insert(compiled_values);
  }
  const std::vector<std::vector<int>> grouped_compiled_combinations(compiled_combinations.begin(), compiled_combinations.end());
  return grouped_compiled_combinations;
}

/// Returns where each compiled knob's value sits in a line of the data set, in kernels_build_config.json's order of the
/// compiled knobs.
///
///   kernel_build_config   the kernel, for its compiled knobs' names
///   settings_path         the kernel's data set, whose first line names its knobs
std::vector<std::size_t> find_compiled_knob_places(const KernelBuildConfig& kernel_build_config, const std::string& settings_path) {
  const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);
  const std::vector<std::string> compiled_knob_names = CompiledKnob::get_compiled_knob_names(kernel_build_config);
  std::vector<std::size_t> compiled_knob_places;
  for (const std::string& compiled_knob_name : compiled_knob_names) {
    const auto name_place = std::find(knob_names.begin(), knob_names.end(), compiled_knob_name);
    if (name_place == knob_names.end()) throw Error(error_message::not_found, compiled_knob_name, settings_path);
    const std::size_t compiled_knob_place = static_cast<std::size_t>(name_place - knob_names.begin());
    compiled_knob_places.push_back(compiled_knob_place);
  }
  return compiled_knob_places;
}

/// Compiles the source once for each combination of the compiled knobs' values it is given, all at once, each into its
/// own object file with its log beside it, and returns every copy with how its build ended.
///
///   kernel_build_config     the kernel, for its name and its knobs
///   compiled_combinations   the combinations to build, as make_compiled_combinations gives them
///   source_path             the kernel's copy file, which nvcc compiles
///   kernel_flags_path       the kernel's flags, as write_kernel_flags writes them
///   build_folder            where the kernel's folder of object files goes; default_build_folder when not given
std::vector<KernelObjectFile> build_kernel(const KernelBuildConfig& kernel_build_config, const std::vector<std::vector<int>>& compiled_combinations, const std::string& source_path, const std::string& kernel_flags_path, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  std::filesystem::create_directories(kernel_folder);

  const std::vector<CompiledKnob> compiled_knobs = CompiledKnob::get_compiled_knobs(kernel_build_config);
  const std::size_t combination_count = CompiledKnob::count_compiled_combinations(compiled_knobs);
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
  const std::size_t copy_count = kernel_object_files.size();
  const std::size_t worker_count = KernelObjectFile::cpu_count();
  print_build_start(kernel_name, copy_count, combination_count, worker_count);
  // As each copy's build ends, a line says which copy it was, by the name its object file and log share.
  const auto on_copy_built = [&kernel_object_files](const KernelCopyBuildResult& kernel_copy_build_result) {
    const std::size_t copy_index = kernel_copy_build_result.get_copy_index();
    const KernelObjectFile& kernel_object_file = kernel_object_files[copy_index];
    const std::vector<int>& compiled_values = kernel_object_file.get_compiled_values();
    const std::string file_stem = make_file_stem_from_compiled_values(compiled_values);
    print_kernel_copy_build_result(kernel_copy_build_result, file_stem);
  };
  // One command runs on each core at a time: when a command finishes, its core takes the next one not yet started.
  const std::vector<KernelCopyBuildResult> kernel_copy_build_results = KernelObjectFile::run_commands_in_parallel(commands, on_copy_built, worker_count);

  // A copy nvcc could not build is kept, marked compile_failed: the model learns from it which settings cannot be
  // built. A copy that built keeps not_run until it is timed.
  for (std::size_t index = 0; index < kernel_object_files.size(); ++index) {
    const KernelCopyBuildResult& kernel_copy_build_result = kernel_copy_build_results[index];
    KernelObjectFile& kernel_object_file = kernel_object_files[index];
    const double build_seconds = kernel_copy_build_result.get_build_seconds();
    kernel_object_file.set_build_seconds(build_seconds);
    const bool built = kernel_copy_build_result.has_built();
    if (built) continue;
    KernelRunResult kernel_run_result;
    kernel_run_result.set_status(RunStatus::compile_failed);
    kernel_object_file.set_kernel_run_result(kernel_run_result);
  }
  return kernel_object_files;
}

/// Prints the line that starts the build: the kernel, how many copies it builds (with build_mode data_set, how many
/// the data set's settings use of how many there are) and how many build at once.
///
///   kernel_name         the kernel's name
///   copy_count          how many copies the build has
///   combination_count   how many combinations of the compiled knobs' values there are
///   worker_count        how many copies build at once
void print_build_start(const std::string& kernel_name, std::size_t copy_count, std::size_t combination_count, std::size_t worker_count) {
  const char* kernel_text = kernel_name.c_str();
  if (build_mode == BuildMode::all) {
    std::printf("building all %zu copies of %s, %zu at once\n", copy_count, kernel_text, worker_count);
    return;
  }
  std::printf("the data set uses %zu of the %zu copies of %s: building them, %zu at once\n", copy_count, combination_count, kernel_text, worker_count);
}

/// Prints one line for a copy whose build ended: which copy, whether it built and how long it took, then how long the
/// whole build has run and about how long it has left.
///
///   kernel_copy_build_result   how the copy's build ended, as run_commands_in_parallel gives it
///   file_stem                  the copy's name, the one its object file and log share
void print_kernel_copy_build_result(const KernelCopyBuildResult& kernel_copy_build_result, const std::string& file_stem) {
  const std::size_t finished_count = kernel_copy_build_result.get_finished_count();
  const std::size_t copy_count = kernel_copy_build_result.get_copy_count();
  const bool built = kernel_copy_build_result.has_built();
  const char* outcome_text = built ? "built " : "failed";
  const double build_seconds = kernel_copy_build_result.get_build_seconds();
  const double elapsed_seconds = kernel_copy_build_result.get_elapsed_seconds();
  const double seconds_left = kernel_copy_build_result.estimate_seconds_left();
  const std::string elapsed_text = make_duration_text(elapsed_seconds);
  const std::string left_text = make_duration_text(seconds_left);
  const char* file_stem_text = file_stem.c_str();
  const char* elapsed_chars = elapsed_text.c_str();
  const char* left_chars = left_text.c_str();
  std::printf("[%4zu/%zu] %-26s %s in %6.1f s | %s so far, about %s left\n", finished_count, copy_count, file_stem_text, outcome_text, build_seconds, elapsed_chars, left_chars);
}

/// Returns a duration as hours, minutes and seconds, the way a clock shows it.
///
///   seconds   the duration
std::string make_duration_text(double seconds) {
  const long long whole_seconds = std::llround(seconds);
  const long long hours = whole_seconds / seconds_per_hour;
  const long long minutes = whole_seconds % seconds_per_hour / seconds_per_minute;
  const long long seconds_past_minute = whole_seconds % seconds_per_minute;
  char duration_text[32];
  std::snprintf(duration_text, sizeof(duration_text), "%lld:%02lld:%02lld", hours, minutes, seconds_past_minute);
  return duration_text;
}

/// Returns the file name, without its extension, that a copy's object file and log share: its compiled knobs' values
/// joined by "_".
///
///   compiled_values   one value for each compiled knob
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
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& kernel_flags_path, const std::string& object_path, const std::string& log_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << compile_only_flag;
  // A compiled knob is a template parameter of the kernel, so each value needs its own build: each compiled knob goes
  // in as a macro of its own. Launched knobs are given when the kernel runs, so they are not in the command.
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

/// Returns the flags every build uses, made from config.h's build settings: the optimization level, the C++ standard
/// and the GPU architecture.
std::string make_nvcc_flags() {
  std::ostringstream flags;
  flags << optimization_flag << optimization_level << ' ' << standard_flag << cpp_standard << ' ' << gencode_flag
        << ' ' << virtual_architecture_prefix << gpu_architecture << ',' << real_architecture_prefix
        << gpu_architecture;
  return flags.str();
}

/// Returns the macro a compiled knob is passed as: knob_macro_prefix, then the knob's name in capitals.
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

/// Returns how long a copy took to build on average, over every copy, failed builds included: the time one core spends
/// on one copy.
///
///   kernel_object_files   every copy build_kernel returned
double compute_mean_build_seconds(const std::vector<KernelObjectFile>& kernel_object_files) {
  if (kernel_object_files.empty()) return 0.0;
  double total_build_seconds = 0.0;
  for (const KernelObjectFile& kernel_object_file : kernel_object_files) {
    const double build_seconds = kernel_object_file.get_build_seconds();
    total_build_seconds += build_seconds;
  }
  const double copy_count = static_cast<double>(kernel_object_files.size());
  return total_build_seconds / copy_count;
}

/// Returns how many seconds have passed since a moment on the steady clock.
///
///   start_time   the moment to count from
double measure_seconds_since(std::chrono::steady_clock::time_point start_time) {
  const std::chrono::steady_clock::time_point now_time = std::chrono::steady_clock::now();
  const std::chrono::duration<double> passed_duration = now_time - start_time;
  return passed_duration.count();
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
std::string make_link_command(const std::string& kernel_flags_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << options_file_flag << ' ' << kernel_flags_path << ' ' << main_path;
  command << ' ' << options_file_flag << ' ' << object_list_path;
  command << ' ' << output_flag << ' ' << program_path;
  return command.str();
}

}  // namespace tuner
