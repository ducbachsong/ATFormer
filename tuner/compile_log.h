// compile_log.h: reads what ptxas reported about a built copy from the copy's log: for each kernel function, its
// registers, its stack, its spills to local memory and its static shared memory. The builder passes ptxas -v, which
// prints them; the training program reads them as the copy's compile numbers.
#ifndef TUNER_COMPILE_LOG_H
#define TUNER_COMPILE_LOG_H

#include <cstddef>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "structures/build/CompiledFunction.h"

namespace tuner {

// ptxas's own spellings, which its report's lines are found by. A kernel function's report starts with its entry line
// and its name in quotes; its properties line names it again, and the line after gives its stack and spills; its used
// line gives its registers and memory, each part apart by a comma, a number first.
constexpr const char* entry_function_text = "Compiling entry function '";
constexpr const char* function_properties_text = "Function properties for ";
constexpr const char* used_text = "Used ";
constexpr const char* registers_text = "registers";
constexpr const char* stack_frame_text = "bytes stack frame";
constexpr const char* spill_stores_text = "bytes spill stores";
constexpr const char* spill_loads_text = "bytes spill loads";
constexpr const char* shared_memory_text = "bytes smem";

std::vector<CompiledFunction> read_compiled_functions(const std::string& log_path);
std::optional<CompiledFunction> find_main_compiled_function(const std::vector<CompiledFunction>& compiled_functions, const std::string& main_kernel_name);
void read_compiled_line(std::vector<CompiledFunction>& compiled_functions, std::string& properties_name, const std::string& line);
void read_compiled_parts(CompiledFunction& compiled_function, const std::string& parts_text);
std::string trim_spaces(const std::string& text);

/// Returns every kernel function ptxas reported in a copy's log, in the log's order. A log without ptxas's report, of
/// a copy that did not build or was built without -v, gives none.
///
///   log_path   the copy's log, as KernelObjectFile's make_log_path gives it
inline std::vector<CompiledFunction> read_compiled_functions(const std::string& log_path) {
  std::vector<CompiledFunction> compiled_functions;
  std::ifstream log_file(log_path);
  if (!log_file) return compiled_functions;
  // The function the last properties line named: its stack line follows on the next line.
  std::string properties_name;
  std::string line;
  while (std::getline(log_file, line)) read_compiled_line(compiled_functions, properties_name, line);
  return compiled_functions;
}

/// Returns the kernel's main function among the copy's functions, the one kernels_build_config.json names as its
/// main_kernel; the others are small ones the shared headers hold. None when the copy has no such function.
///
///   compiled_functions   the copy's functions, as read_compiled_functions gives them
///   main_kernel_name     the main function's name, as kernels_build_config.json gives it
inline std::optional<CompiledFunction> find_main_compiled_function(const std::vector<CompiledFunction>& compiled_functions, const std::string& main_kernel_name) {
  // ptxas writes each name mangled: the name's length, the name, then its template arguments and parameters. With its
  // length in front, the main function's name is part of no other function's name, not even of one that starts with it.
  const std::size_t name_length = main_kernel_name.size();
  const std::string name_length_text = std::to_string(name_length);
  const std::string mangled_name_part = name_length_text + main_kernel_name;
  for (const CompiledFunction& compiled_function : compiled_functions) {
    const std::string& function_name = compiled_function.get_name();
    const bool is_main = function_name.find(mangled_name_part) != std::string::npos;
    if (is_main) return compiled_function;
  }
  return std::nullopt;
}

/// Reads one line of the log into the functions: an entry line starts a new function, a properties line says which
/// function the stack line after it is for, and a stack line or a used line fills in the last function's numbers.
///
///   compiled_functions   the functions read so far; written
///   properties_name      the function the last properties line named; written
///   line                 the line
inline void read_compiled_line(std::vector<CompiledFunction>& compiled_functions, std::string& properties_name, const std::string& line) {
  const std::size_t entry_place = line.find(entry_function_text);
  if (entry_place != std::string::npos) {
    const std::size_t entry_text_length = std::strlen(entry_function_text);
    const std::size_t name_start = entry_place + entry_text_length;
    const std::size_t name_end = line.find('\'', name_start);
    const std::string function_name = line.substr(name_start, name_end - name_start);
    CompiledFunction compiled_function;
    compiled_function.set_name(function_name);
    compiled_functions.push_back(compiled_function);
    return;
  }
  const std::size_t properties_place = line.find(function_properties_text);
  if (properties_place != std::string::npos) {
    const std::size_t properties_text_length = std::strlen(function_properties_text);
    const std::size_t name_start = properties_place + properties_text_length;
    const std::string function_name = line.substr(name_start);
    properties_name = trim_spaces(function_name);
    return;
  }
  if (compiled_functions.empty()) return;
  CompiledFunction& last_compiled_function = compiled_functions.back();
  // The stack line of a device function the kernel calls names no kernel function: it is left out.
  const std::size_t stack_place = line.find(stack_frame_text);
  const bool is_stack_line = stack_place != std::string::npos;
  const std::string& last_function_name = last_compiled_function.get_name();
  const bool is_last_function = properties_name == last_function_name;
  if (is_stack_line && is_last_function) {
    read_compiled_parts(last_compiled_function, line);
    return;
  }
  const std::size_t used_place = line.find(used_text);
  if (used_place == std::string::npos) return;
  const std::size_t used_text_length = std::strlen(used_text);
  const std::size_t parts_start = used_place + used_text_length;
  const std::string parts_text = line.substr(parts_start);
  read_compiled_parts(last_compiled_function, parts_text);
}

/// Reads the parts of a stack line or a used line, each a number and what it counts, into a function's numbers. A part
/// that starts with no number, or counts something else, is left out.
///
///   compiled_function   the function; written
///   parts_text          the parts, apart by commas
inline void read_compiled_parts(CompiledFunction& compiled_function, const std::string& parts_text) {
  std::istringstream parts_stream(parts_text);
  std::string part;
  while (std::getline(parts_stream, part, ',')) {
    std::istringstream part_stream(part);
    double number = 0.0;
    part_stream >> number;
    if (!part_stream) continue;
    std::string counted_text;
    std::getline(part_stream, counted_text);
    const std::string counted = trim_spaces(counted_text);
    if (counted == registers_text) compiled_function.set_registers_per_thread(number);
    if (counted == stack_frame_text) compiled_function.set_stack_frame_bytes(number);
    if (counted == spill_stores_text) compiled_function.set_spill_store_bytes(number);
    if (counted == spill_loads_text) compiled_function.set_spill_load_bytes(number);
    if (counted == shared_memory_text) compiled_function.set_static_shared_bytes(number);
  }
}

/// Returns the text without the spaces at its start and end.
///
///   text   the text
inline std::string trim_spaces(const std::string& text) {
  const std::size_t first = text.find_first_not_of(" \t\r");
  if (first == std::string::npos) return "";
  const std::size_t last = text.find_last_not_of(" \t\r");
  return text.substr(first, last - first + 1);
}

}  // namespace tuner

#endif  // TUNER_COMPILE_LOG_H
