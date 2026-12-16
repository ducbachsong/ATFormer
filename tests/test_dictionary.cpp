// test_dictionary.cpp: checks dictionary.json against the kernels the configs list. Every value data_set_config.json
// gives any kernel's knobs must have a token id, so no setting the tuner reads can fail to become tokens halfway through
// a run. Every token must be one some row can hold: a kernel the configs list, or a value one of its knobs takes, so the
// model has no row it never trains. Every knob read by its value, every category and every number needs its hidden
// token, which a row that hides it holds, and the token ids run from 1 with no gap and none twice, so the model's table
// has no row no token uses. Every number and occupancy limit
// profile_config.json names must have its token too, so what Nsight Compute measures has a place in the row. It runs on
// the CPU, from the repository's root, prints each problem, and fails if there is one.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../third_party/json.hpp"
#include "../tuner/config.h"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/KernelBuildConfig.h"
#include "../tuner/structures/build/Knob.h"
#include "../tuner/structures/cost_model/Tokenizer.h"
#include "../tuner/structures/run/ProfileConfig.h"

namespace tuner {

std::vector<std::string> find_values_without_token(const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer);
void add_kernel_values_without_token(std::vector<std::string>& problems, const KernelBuildConfig& kernel_build_config, const Tokenizer& tokenizer);
bool has_token(const Tokenizer& tokenizer, const std::string& knob_name, int knob_value);
std::vector<std::string> find_unused_tokens(const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer);
void add_unused_kernel_tokens(std::vector<std::string>& problems, const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer);
void add_unused_knob_tokens(std::vector<std::string>& problems, const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer);
std::set<std::string> collect_used_knob_values(const std::vector<KernelBuildConfig>& kernels_build_config);
std::string make_knob_value_text(const std::string& knob_name, const std::string& value_text);
std::vector<std::string> find_names_without_hidden_token(const Tokenizer& tokenizer);
void add_knobs_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer);
void add_categories_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer, const char* side_key);
void add_numbers_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer, const char* side_key);
std::vector<std::string> find_token_id_problems(const Tokenizer& tokenizer);
void collect_token_ids(std::vector<int>& token_ids, const nlohmann::ordered_json& part_json);
std::vector<std::string> find_profile_names_without_token(const ProfileConfig& profile_config, const Tokenizer& tokenizer);
bool has_number_token(const Tokenizer& tokenizer, const std::string& number_name);
void print_problems(const std::vector<std::string>& problems, const char* problem_kind);
void print_check_result(std::size_t problem_count, std::size_t kernel_count);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::vector<KernelBuildConfig> kernels_build_config = KernelBuildConfig::read_kernels_build_config();
    const Tokenizer tokenizer;
    const ProfileConfig profile_config = ProfileConfig::read_profile_config();
    const std::vector<std::string> values_without_token = find_values_without_token(kernels_build_config, tokenizer);
    const std::vector<std::string> unused_tokens = find_unused_tokens(kernels_build_config, tokenizer);
    const std::vector<std::string> names_without_hidden_token = find_names_without_hidden_token(tokenizer);
    const std::vector<std::string> token_id_problems = find_token_id_problems(tokenizer);
    const std::vector<std::string> profile_names_without_token = find_profile_names_without_token(profile_config, tokenizer);
    print_problems(values_without_token, "no token id");
    print_problems(unused_tokens, "unused token");
    print_problems(names_without_hidden_token, "no hidden token");
    print_problems(token_id_problems, "token id");
    print_problems(profile_names_without_token, "profile name without a token");
    const std::size_t problem_count = values_without_token.size() + unused_tokens.size() + names_without_hidden_token.size() + token_id_problems.size() + profile_names_without_token.size();
    const std::size_t kernel_count = kernels_build_config.size();
    print_check_result(problem_count, kernel_count);
    if (problem_count > 0) return EXIT_FAILURE;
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
  std::vector<std::string> problems;
  for (const KernelBuildConfig& kernel_build_config : kernels_build_config) {
    add_kernel_values_without_token(problems, kernel_build_config, tokenizer);
  }
  return problems;
}

/// Adds to the list every value of one kernel's knobs that has no token id: the kernel, the knob and the value.
///
///   problems              the values found so far without a token id; written
///   kernel_build_config   the kernel, with its knobs' values
///   tokenizer             the tokenizer, holding dictionary.json
void add_kernel_values_without_token(std::vector<std::string>& problems, const KernelBuildConfig& kernel_build_config, const Tokenizer& tokenizer) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const std::vector<int>& knob_values = knob.get_values();
    for (const int knob_value : knob_values) {
      const bool is_found = has_token(tokenizer, knob_name, knob_value);
      if (is_found) continue;
      const std::string value_text = std::to_string(knob_value);
      const std::string knob_value_text = make_knob_value_text(knob_name, value_text);
      problems.push_back(kernel_name + " " + knob_value_text);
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

/// Returns every token of dictionary.json's kernels and knobs that no row can hold: a kernel the configs do not list, a
/// knob no kernel has, or a value no kernel's knob takes. Every category and number is a field of every row, so those
/// are always held.
///
///   kernels_build_config   every kernel kernels_build_config.json lists, with its knobs' values
///   tokenizer              the tokenizer, holding dictionary.json
std::vector<std::string> find_unused_tokens(const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer) {
  std::vector<std::string> problems;
  add_unused_kernel_tokens(problems, kernels_build_config, tokenizer);
  add_unused_knob_tokens(problems, kernels_build_config, tokenizer);
  return problems;
}

/// Adds to the list every kernel token whose kernel kernels_build_config.json does not list.
///
///   problems               the tokens found so far that no row holds; written
///   kernels_build_config   every kernel kernels_build_config.json lists
///   tokenizer              the tokenizer, holding dictionary.json
void add_unused_kernel_tokens(std::vector<std::string>& problems, const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer) {
  std::set<std::string> kernel_names;
  for (const KernelBuildConfig& kernel_build_config : kernels_build_config) {
    const std::string& kernel_name = kernel_build_config.get_name();
    kernel_names.insert(kernel_name);
  }
  const nlohmann::ordered_json& dictionary = tokenizer.get_dictionary();
  const nlohmann::ordered_json& kernels_json = dictionary.at(dictionary_kernel_key);
  for (auto kernel_place = kernels_json.begin(); kernel_place != kernels_json.end(); ++kernel_place) {
    const std::string& kernel_name = kernel_place.key();
    const bool is_listed = kernel_names.count(kernel_name) > 0;
    if (!is_listed) problems.push_back(kernel_name);
  }
}

/// Adds to the list every knob token that no kernel's settings can give: a size knob no kernel has, or a value no
/// kernel's knob takes. A knob's hidden token is held by every row that hides the knob.
///
///   problems               the tokens found so far that no row holds; written
///   kernels_build_config   every kernel kernels_build_config.json lists, with its knobs' values
///   tokenizer              the tokenizer, holding dictionary.json
void add_unused_knob_tokens(std::vector<std::string>& problems, const std::vector<KernelBuildConfig>& kernels_build_config, const Tokenizer& tokenizer) {
  const std::set<std::string> used_knob_values = collect_used_knob_values(kernels_build_config);
  const nlohmann::ordered_json& dictionary = tokenizer.get_dictionary();
  const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
  for (auto knob_place = knobs_json.begin(); knob_place != knobs_json.end(); ++knob_place) {
    const std::string& knob_name = knob_place.key();
    const nlohmann::ordered_json& knob_json = knob_place.value();
    // A size has one token id, held whenever some kernel has the knob at all.
    const bool is_size = knob_json.is_number();
    if (is_size) {
      const std::string knob_text = make_knob_value_text(knob_name, "");
      const bool is_used = used_knob_values.count(knob_text) > 0;
      if (!is_used) problems.push_back(knob_name);
      continue;
    }
    for (auto value_place = knob_json.begin(); value_place != knob_json.end(); ++value_place) {
      const std::string& value_text = value_place.key();
      const bool is_hidden_token = value_text == hidden_value_text;
      if (is_hidden_token) continue;
      const std::string knob_value_text = make_knob_value_text(knob_name, value_text);
      const bool is_used = used_knob_values.count(knob_value_text) > 0;
      if (!is_used) problems.push_back(knob_value_text);
    }
  }
}

/// Returns every knob value some kernel takes, each as make_knob_value_text writes it, and every knob some kernel has,
/// with no value.
///
///   kernels_build_config   every kernel kernels_build_config.json lists, with its knobs' values
std::set<std::string> collect_used_knob_values(const std::vector<KernelBuildConfig>& kernels_build_config) {
  std::set<std::string> used_knob_values;
  for (const KernelBuildConfig& kernel_build_config : kernels_build_config) {
    const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
    for (const Knob& knob : knobs) {
      const std::string& knob_name = knob.get_name();
      const std::string knob_text = make_knob_value_text(knob_name, "");
      used_knob_values.insert(knob_text);
      const std::vector<int>& knob_values = knob.get_values();
      for (const int knob_value : knob_values) {
        const std::string value_text = std::to_string(knob_value);
        const std::string knob_value_text = make_knob_value_text(knob_name, value_text);
        used_knob_values.insert(knob_value_text);
      }
    }
  }
  return used_knob_values;
}

/// Returns a knob and one of its values as one line of text.
///
///   knob_name    the knob
///   value_text   the value, as dictionary.json writes it; empty for the knob alone
std::string make_knob_value_text(const std::string& knob_name, const std::string& value_text) {
  return knob_name + " " + value_text;
}

/// Returns every knob read by its value, category and number that has no hidden token: a row that hides it would have
/// no token to stand in for it.
///
///   tokenizer   the tokenizer, holding dictionary.json
std::vector<std::string> find_names_without_hidden_token(const Tokenizer& tokenizer) {
  std::vector<std::string> problems;
  add_knobs_without_hidden_token(problems, tokenizer);
  add_categories_without_hidden_token(problems, tokenizer, dictionary_input_key);
  add_categories_without_hidden_token(problems, tokenizer, dictionary_hidden_key);
  add_numbers_without_hidden_token(problems, tokenizer, dictionary_input_key);
  add_numbers_without_hidden_token(problems, tokenizer, dictionary_hidden_key);
  return problems;
}

/// Adds to the list every knob read by its value that has no hidden token.
///
///   problems    the names found so far without a hidden token; written
///   tokenizer   the tokenizer, holding dictionary.json
void add_knobs_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer) {
  const std::vector<std::string> knob_names = tokenizer.list_dictionary_value_knob_names();
  for (const std::string& knob_name : knob_names) {
    try {
      tokenizer.find_knob_token_id(knob_name, hidden_value_text);
    } catch (const nlohmann::ordered_json::out_of_range&) {
      problems.push_back(knob_name);
    }
  }
}

/// Adds to the list every category on one side of dictionary.json that has no hidden token.
///
///   problems    the names found so far without a hidden token; written
///   tokenizer   the tokenizer, holding dictionary.json
///   side_key    dictionary_input_key or dictionary_hidden_key
void add_categories_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer, const char* side_key) {
  const std::vector<std::string> category_names = tokenizer.list_category_names(side_key);
  for (const std::string& category_name : category_names) {
    try {
      tokenizer.find_category_token_id(side_key, category_name, hidden_value_text);
    } catch (const nlohmann::ordered_json::out_of_range&) {
      problems.push_back(category_name);
    }
  }
}

/// Adds to the list every number on one side of dictionary.json that has no hidden token, or no token to go in with its
/// value.
///
///   problems    the names found so far without a hidden token; written
///   tokenizer   the tokenizer, holding dictionary.json
///   side_key    dictionary_input_key or dictionary_hidden_key
void add_numbers_without_hidden_token(std::vector<std::string>& problems, const Tokenizer& tokenizer, const char* side_key) {
  const std::vector<std::string> number_names = tokenizer.list_number_names(side_key);
  for (const std::string& number_name : number_names) {
    try {
      tokenizer.find_number_token_id(side_key, number_name, hidden_value_text);
      tokenizer.find_number_token_id(side_key, number_name, number_value_key);
    } catch (const nlohmann::ordered_json::out_of_range&) {
      problems.push_back(number_name);
    }
  }
}

/// Returns each token id that is missing between 1 and the count of tokens, given twice, or past the count.
///
///   tokenizer   the tokenizer, holding dictionary.json
std::vector<std::string> find_token_id_problems(const Tokenizer& tokenizer) {
  std::vector<int> token_ids;
  const nlohmann::ordered_json& dictionary = tokenizer.get_dictionary();
  collect_token_ids(token_ids, dictionary);
  const int token_count = static_cast<int>(token_ids.size());
  // How many tokens have each id; the id 0 is no token's.
  std::vector<int> token_id_counts(token_ids.size() + 1, 0);
  std::vector<std::string> problems;
  for (const int token_id : token_ids) {
    const bool is_in_range = token_id >= 1 && token_id <= token_count;
    if (!is_in_range) {
      const std::string token_id_text = std::to_string(token_id);
      problems.push_back(token_id_text + " is past the count of tokens");
      continue;
    }
    ++token_id_counts[token_id];
  }
  for (int token_id = 1; token_id <= token_count; ++token_id) {
    const int token_id_count = token_id_counts[token_id];
    const std::string token_id_text = std::to_string(token_id);
    if (token_id_count == 0) problems.push_back(token_id_text + " is missing");
    if (token_id_count > 1) problems.push_back(token_id_text + " is given more than once");
  }
  return problems;
}

/// Adds every token id in a part of dictionary.json to the list, looking inside each group it holds.
///
///   token_ids   the token ids found so far; written
///   part_json   a part of dictionary.json: token ids, or groups of them
void collect_token_ids(std::vector<int>& token_ids, const nlohmann::ordered_json& part_json) {
  for (const nlohmann::ordered_json& entry_json : part_json) {
    if (entry_json.is_object()) {
      collect_token_ids(token_ids, entry_json);
      continue;
    }
    const int token_id = entry_json.get<int>();
    token_ids.push_back(token_id);
  }
}

/// Returns every number and occupancy limit profile_config.json names that dictionary.json has no token for: a number
/// must be one of its numbers, input or hidden, and a limit one of occupancy_limit's values.
///
///   profile_config   profile_config.json
///   tokenizer        the tokenizer, holding dictionary.json
std::vector<std::string> find_profile_names_without_token(const ProfileConfig& profile_config, const Tokenizer& tokenizer) {
  std::vector<std::string> problems;
  const std::map<std::string, std::vector<std::string>>& number_metrics = profile_config.get_number_metrics();
  for (const auto& number_entry : number_metrics) {
    const std::string& number_name = number_entry.first;
    const bool is_found = has_number_token(tokenizer, number_name);
    if (!is_found) problems.push_back(number_name);
  }
  const std::map<std::string, std::string>& occupancy_limit_metrics = profile_config.get_occupancy_limit_metrics();
  for (const auto& occupancy_limit_entry : occupancy_limit_metrics) {
    const std::string& resource_name = occupancy_limit_entry.first;
    try {
      tokenizer.find_category_token_id(dictionary_input_key, occupancy_limit_key, resource_name);
    } catch (const nlohmann::ordered_json::out_of_range&) {
      const std::string limit_text = make_knob_value_text(occupancy_limit_key, resource_name);
      problems.push_back(limit_text);
    }
  }
  return problems;
}

/// Returns whether dictionary.json has a token for this number, on either side.
///
///   tokenizer     the tokenizer, holding dictionary.json
///   number_name   the number's name
bool has_number_token(const Tokenizer& tokenizer, const std::string& number_name) {
  const std::vector<std::string> input_number_names = tokenizer.list_number_names(dictionary_input_key);
  const std::vector<std::string> hidden_number_names = tokenizer.list_number_names(dictionary_hidden_key);
  const auto input_place = std::find(input_number_names.begin(), input_number_names.end(), number_name);
  const auto hidden_place = std::find(hidden_number_names.begin(), hidden_number_names.end(), number_name);
  return input_place != input_number_names.end() || hidden_place != hidden_number_names.end();
}

/// Prints each problem of one kind on a line of its own.
///
///   problems       the problems, each as one line of text
///   problem_kind   what kind of problem they are
void print_problems(const std::vector<std::string>& problems, const char* problem_kind) {
  for (const std::string& problem : problems) {
    const char* problem_text = problem.c_str();
    std::printf("%s: %s\n", problem_kind, problem_text);
  }
}

/// Prints whether the check passed.
///
///   problem_count   how many problems were found
///   kernel_count    how many kernels were checked
void print_check_result(std::size_t problem_count, std::size_t kernel_count) {
  if (problem_count == 0) {
    std::printf("ok: dictionary.json fits the %zu kernels' knobs and profile_config.json, every token is used and the ids have no gap\n", kernel_count);
    return;
  }
  std::printf("failed: %zu problems in dictionary.json\n", problem_count);
}

}  // namespace tuner
