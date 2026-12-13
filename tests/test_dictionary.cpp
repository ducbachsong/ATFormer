// test_dictionary.cpp: checks that dictionary.json has a token id for every value data_set_config.json gives any
// kernel's knobs, so no setting the tuner reads can fail to become tokens halfway through a run. It runs on the CPU,
// from the repository's root, prints each value without a token id, and fails if there is one.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "../third_party/json.hpp"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/build/Knob.h"
#include "../tuner/structures/cost_model/Tokenizer.h"

namespace tuner {

std::vector<std::string> find_values_without_token(const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer);
void add_kernel_values_without_token(std::vector<std::string>& missing_values, const KernelBuildConfig& kernel_build_config, const Tokenizer& tokenizer);
bool has_token(const Tokenizer& tokenizer, const std::string& knob_name, int knob_value);
std::string make_missing_value_text(const std::string& kernel_name, const std::string& knob_name, int knob_value);
void print_values_without_token(const std::vector<std::string>& missing_values, std::size_t kernel_count);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::vector<KernelBuildConfig> kernels_build_config = KernelBuildConfig::read_kernels_build_config();
    const Tokenizer tokenizer;
    const std::vector<std::string> missing_values = find_values_without_token(kernels_build_config, tokenizer);
    const std::size_t kernel_count = kernels_build_config.size();
    print_values_without_token(missing_values, kernel_count);
    if (!missing_values.empty()) return EXIT_FAILURE;
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Returns every knob value of every kernel that has no token id, each as one line of text.
///
///   kernels_build_config   every kernel kernels_build_config.json lists, with its knobs' values
///   tokenizer              the tokenizer, holding dictionary.json
std::vector<std::string> find_values_without_token(const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer) {
  std::vector<std::string> missing_values;
  for (const KernelBuildConfig& kernel_build_config : kernels_build_config) {
    add_kernel_values_without_token(missing_values, kernel_build_config, tokenizer);
  }
  return missing_values;
}

/// Adds to the list every value of one kernel's knobs that has no token id.
///
///   missing_values        the values found so far without a token id; written
///   kernel_build_config   the kernel, with its knobs' values
///   tokenizer             the tokenizer, holding dictionary.json
void add_kernel_values_without_token(std::vector<std::string>& missing_values, const KernelBuildConfig& kernel_build_config, const Tokenizer& tokenizer) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const std::vector<int>& knob_values = knob.get_values();
    for (const int knob_value : knob_values) {
      const bool is_found = has_token(tokenizer, knob_name, knob_value);
      if (is_found) continue;
      const std::string missing_value = make_missing_value_text(kernel_name, knob_name, knob_value);
      missing_values.push_back(missing_value);
    }
  }
}

/// Returns whether the tokenizer can turn this one knob value into a token id.
///
///   tokenizer    the tokenizer, holding dictionary.json
///   knob_name    the knob's name
///   knob_value   one of its values
bool has_token(const Tokenizer& tokenizer, const std::string& knob_name, int knob_value) {
  const std::vector<std::string> knob_names = {knob_name};
  const std::vector<int> knob_values = {knob_value};
  // The tokenizer looks each knob and value up with at(), which throws when dictionary.json has no entry for it.
  try {
    tokenizer.convert_setting_to_token_ids(knob_names, knob_values);
  } catch (const nlohmann::ordered_json::out_of_range&) {
    return false;
  }
  return true;
}

/// Returns one value without a token id as a line of text: the kernel, the knob and the value.
///
///   kernel_name   the kernel whose knob has the value
///   knob_name     the knob
///   knob_value    the value
std::string make_missing_value_text(const std::string& kernel_name, const std::string& knob_name, int knob_value) {
  const std::string value_text = std::to_string(knob_value);
  return kernel_name + " " + knob_name + " " + value_text;
}

/// Prints each value without a token id, then whether the check passed.
///
///   missing_values   the values without a token id, as find_values_without_token gives them
///   kernel_count     how many kernels were checked
void print_values_without_token(const std::vector<std::string>& missing_values, std::size_t kernel_count) {
  for (const std::string& missing_value : missing_values) {
    const char* missing_text = missing_value.c_str();
    std::printf("no token id: %s\n", missing_text);
  }
  const std::size_t missing_count = missing_values.size();
  if (missing_count == 0) {
    std::printf("ok: every knob value of %zu kernels has a token id\n", kernel_count);
    return;
  }
  std::printf("failed: %zu knob values have no token id\n", missing_count);
}

}  // namespace tuner
