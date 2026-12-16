// Tokenizer.h: turns what is known about a kernel's settings into the model's rows, using dictionary.json.
//
// A row is one token for the kernel, one for each knob, then one for each category and number dictionary.json names:
// first the inputs, which the model reads, then the hidden fields, whose values the model predicts. A knob read by its
// value, and a category, has a token id for each value. A size and a number have one token id each, and their value
// goes to the model on its own, normalized. A hidden field's token is its id alone, whatever its real value: the real
// value is what the model's output at that token is compared with.
#ifndef TUNER_STRUCTURES_COST_MODEL_TOKENIZER_H
#define TUNER_STRUCTURES_COST_MODEL_TOKENIZER_H

#include <cmath>
#include <cstddef>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "../../config.h"
#include "../Error.h"
#include "../run/KernelSettingRow.h"
#include "NumberStatistic.h"
#include "RowToken.h"
#include "../../../third_party/json.hpp"

namespace tuner {

/// Turns settings, and what is known about them, into rows of tokens: each token's id and value, and at each hidden
/// field the real value the model learns to predict.
class Tokenizer {
 private:
  nlohmann::ordered_json dictionary_;  // dictionary.json as it is in the file.
  int vocab_size_ = 0;  // How many token ids there are, 0 included: the model's table has one row for each.

 public:
  const nlohmann::ordered_json& get_dictionary() const { return dictionary_; }
  void set_dictionary(const nlohmann::ordered_json& dictionary) { dictionary_ = dictionary; }
  int get_vocab_size() const { return vocab_size_; }
  void set_vocab_size(int vocab_size) { vocab_size_ = vocab_size; }

  /// Makes a tokenizer holding dictionary.json and its vocab_size, read when the tokenizer is made.
  ///
  ///   path   the dictionary.json to read; default_dictionary_path when not given
  explicit Tokenizer(const std::string& path = default_dictionary_path) {
    std::ifstream file(path);
    if (!file) throw Error(error_message::cannot_open, path);
    const nlohmann::ordered_json dictionary = nlohmann::ordered_json::parse(file);
    const int vocab_size = count_vocab_size(dictionary);
    set_dictionary(dictionary);
    set_vocab_size(vocab_size);
  }

  /// Returns one setting's token ids, in the setting's order: a size's one token id, or the token id of the value of a
  /// knob read by its value.
  ///
  ///   knob_names    the knobs' names, as the settings file's first line gives them
  ///   knob_values   the setting's values, in the same order
  std::vector<int> convert_setting_to_token_ids(const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    std::vector<int> token_ids;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
      // A size's entry is its one token id; any other knob's is a group of them, one for each value.
      const bool is_size = knob_json.is_number();
      if (is_size) {
        const int token_id = knob_json.get<int>();
        token_ids.push_back(token_id);
        continue;
      }
      // JSON keys are text, so the value is looked up as text.
      const int knob_value = knob_values[knob_index];
      const std::string value_text = std::to_string(knob_value);
      const nlohmann::ordered_json& token_json = knob_json.at(value_text);
      const int token_id = token_json.get<int>();
      token_ids.push_back(token_id);
    }
    return token_ids;
  }

  /// Returns one setting's token values, in the setting's order: a size normalized, (log2(size) - size_log2_mean) /
  /// size_log2_spread, and 0 for a knob read by its value, whose token id already says its value.
  ///
  ///   knob_names    the knobs' names, as the settings file's first line gives them
  ///   knob_values   the setting's values, in the same order
  std::vector<float> convert_setting_to_token_values(const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    std::vector<float> token_values;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
      // A size's entry is its one token id; any other knob's is a group of them, one for each value.
      const bool is_size = knob_json.is_number();
      if (!is_size) {
        token_values.push_back(0.0f);
        continue;
      }
      const int knob_value = knob_values[knob_index];
      const float size_log2 = std::log2(static_cast<float>(knob_value));
      const float token_value = (size_log2 - size_log2_mean) / size_log2_spread;
      token_values.push_back(token_value);
    }
    return token_values;
  }

  /// Returns one setting's row of tokens: the kernel, the knobs, the input categories and numbers, then the hidden
  /// categories and numbers, each with its real value when it is known.
  ///
  ///   kernel_name          the kernel's name in dictionary.json
  ///   knob_names           the knobs' names, as the settings file's first line gives them
  ///   kernel_setting_row   the setting and what is known about it
  ///   number_statistics    each number's mean and spread, by its name, as make_number_statistics gives them
  std::vector<RowToken> convert_row_to_tokens(const std::string& kernel_name, const std::vector<std::string>& knob_names, const KernelSettingRow& kernel_setting_row, const std::map<std::string, NumberStatistic>& number_statistics) const {
    std::vector<RowToken> row_tokens;
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& kernels_json = dictionary.at(dictionary_kernel_key);
    const nlohmann::ordered_json& kernel_token_json = kernels_json.at(kernel_name);
    const int kernel_token_id = kernel_token_json.get<int>();
    RowToken kernel_row_token;
    kernel_row_token.set_token_id(kernel_token_id);
    row_tokens.push_back(kernel_row_token);

    const KernelSetting& kernel_setting = kernel_setting_row.get_kernel_setting();
    const std::vector<int>& knob_values = kernel_setting.get_knob_values();
    const std::vector<int> knob_token_ids = convert_setting_to_token_ids(knob_names, knob_values);
    const std::vector<float> knob_token_values = convert_setting_to_token_values(knob_names, knob_values);
    for (std::size_t knob_index = 0; knob_index < knob_token_ids.size(); ++knob_index) {
      const int knob_token_id = knob_token_ids[knob_index];
      const float knob_token_value = knob_token_values[knob_index];
      RowToken knob_row_token;
      knob_row_token.set_token_id(knob_token_id);
      knob_row_token.set_token_value(knob_token_value);
      row_tokens.push_back(knob_row_token);
    }

    add_input_category_tokens(row_tokens, kernel_setting_row);
    add_input_number_tokens(row_tokens, kernel_setting_row, number_statistics);
    add_hidden_category_tokens(row_tokens, kernel_setting_row);
    add_hidden_number_tokens(row_tokens, kernel_setting_row, number_statistics);
    return row_tokens;
  }

  /// Adds a token for each input category: its value's token id when the value is known, and its hidden token's id
  /// when it is not.
  ///
  ///   row_tokens           the row so far; written
  ///   kernel_setting_row   the setting and what is known about it
  void add_input_category_tokens(std::vector<RowToken>& row_tokens, const KernelSettingRow& kernel_setting_row) const {
    const std::vector<std::string> category_names = list_category_names(dictionary_input_key);
    for (const std::string& category_name : category_names) {
      const bool is_known = kernel_setting_row.has_category_value(category_name);
      const std::string value_name = is_known ? kernel_setting_row.get_category_value(category_name) : hidden_value_text;
      const int token_id = find_category_token_id(dictionary_input_key, category_name, value_name);
      RowToken row_token;
      row_token.set_token_id(token_id);
      row_tokens.push_back(row_token);
    }
  }

  /// Adds a token for each input number: its token id, with its normalized value when the value is known and 0, the
  /// mean, when it is not.
  ///
  ///   row_tokens           the row so far; written
  ///   kernel_setting_row   the setting and what is known about it
  ///   number_statistics    each number's mean and spread, by its name
  void add_input_number_tokens(std::vector<RowToken>& row_tokens, const KernelSettingRow& kernel_setting_row, const std::map<std::string, NumberStatistic>& number_statistics) const {
    const std::vector<std::string> number_names = list_number_names(dictionary_input_key);
    for (const std::string& number_name : number_names) {
      const int token_id = find_number_token_id(dictionary_input_key, number_name);
      RowToken row_token;
      row_token.set_token_id(token_id);
      const bool is_known = kernel_setting_row.has_number_value(number_name);
      if (is_known) {
        const double number_value = kernel_setting_row.get_number_value(number_name);
        const NumberStatistic& number_statistic = number_statistics.at(number_name);
        const float token_value = normalize_number(number_value, number_statistic);
        row_token.set_token_value(token_value);
      }
      row_tokens.push_back(row_token);
    }
  }

  /// Adds a token for each hidden category: its hidden token's id, and its value's row in the category head when the
  /// value is known.
  ///
  ///   row_tokens           the row so far; written
  ///   kernel_setting_row   the setting and what is known about it
  void add_hidden_category_tokens(std::vector<RowToken>& row_tokens, const KernelSettingRow& kernel_setting_row) const {
    const std::vector<std::string> category_names = list_category_names(dictionary_hidden_key);
    for (const std::string& category_name : category_names) {
      const int token_id = find_category_token_id(dictionary_hidden_key, category_name, hidden_value_text);
      RowToken row_token;
      row_token.set_token_id(token_id);
      const bool is_known = kernel_setting_row.has_category_value(category_name);
      if (is_known) {
        const std::string& value_name = kernel_setting_row.get_category_value(category_name);
        const int real_category_row = find_category_row(category_name, value_name);
        row_token.set_real_category_row(real_category_row);
        row_token.set_has_real_category(true);
      }
      row_tokens.push_back(row_token);
    }
  }

  /// Adds a token for each hidden number: its token id, and its normalized real value when the value is known.
  ///
  ///   row_tokens           the row so far; written
  ///   kernel_setting_row   the setting and what is known about it
  ///   number_statistics    each number's mean and spread, by its name
  void add_hidden_number_tokens(std::vector<RowToken>& row_tokens, const KernelSettingRow& kernel_setting_row, const std::map<std::string, NumberStatistic>& number_statistics) const {
    const std::vector<std::string> number_names = list_number_names(dictionary_hidden_key);
    for (const std::string& number_name : number_names) {
      const int token_id = find_number_token_id(dictionary_hidden_key, number_name);
      RowToken row_token;
      row_token.set_token_id(token_id);
      const bool is_known = kernel_setting_row.has_number_value(number_name);
      if (is_known) {
        const double number_value = kernel_setting_row.get_number_value(number_name);
        const NumberStatistic& number_statistic = number_statistics.at(number_name);
        const float real_value = normalize_number(number_value, number_statistic);
        row_token.set_real_value(real_value);
        row_token.set_has_real_value(true);
      }
      row_tokens.push_back(row_token);
    }
  }

  /// Returns the names of a row's fields after the kernel and the knobs, in the row's order: the input categories, the
  /// input numbers, the hidden categories, then the hidden numbers.
  std::vector<std::string> list_field_names() const {
    const std::vector<std::string> input_category_names = list_category_names(dictionary_input_key);
    const std::vector<std::string> input_number_names = list_number_names(dictionary_input_key);
    const std::vector<std::string> hidden_category_names = list_category_names(dictionary_hidden_key);
    const std::vector<std::string> hidden_number_names = list_number_names(dictionary_hidden_key);
    std::vector<std::string> field_names;
    for (const std::string& category_name : input_category_names) field_names.push_back(category_name);
    for (const std::string& number_name : input_number_names) field_names.push_back(number_name);
    for (const std::string& category_name : hidden_category_names) field_names.push_back(category_name);
    for (const std::string& number_name : hidden_number_names) field_names.push_back(number_name);
    return field_names;
  }

  /// Returns how many tokens a row has: the kernel's, one for each knob and one for each field.
  ///
  ///   knob_count   how many knobs a setting has
  std::size_t count_row_tokens(std::size_t knob_count) const {
    const std::vector<std::string> field_names = list_field_names();
    const std::size_t field_count = field_names.size();
    return 1 + knob_count + field_count;
  }

  /// Returns where a field's token sits in a row, counted from 0.
  ///
  ///   knob_count   how many knobs a setting has
  ///   field_name   the field's name in dictionary.json
  std::size_t find_field_place(std::size_t knob_count, const std::string& field_name) const {
    const std::vector<std::string> field_names = list_field_names();
    for (std::size_t field_index = 0; field_index < field_names.size(); ++field_index) {
      const std::string& listed_field_name = field_names[field_index];
      const bool is_found = listed_field_name == field_name;
      if (is_found) return 1 + knob_count + field_index;
    }
    throw Error(error_message::not_found, field_name, default_dictionary_path);
  }

  /// Returns how much each token's loss counts, one weight for each token of a row: speed_loss_weight at the speed,
  /// other_fields_loss_weight shared evenly by the other hidden fields, and 0 at the inputs, which have no loss.
  ///
  ///   knob_count   how many knobs a setting has
  std::vector<float> list_loss_weights(std::size_t knob_count) const {
    const std::vector<std::string> input_category_names = list_category_names(dictionary_input_key);
    const std::vector<std::string> input_number_names = list_number_names(dictionary_input_key);
    const std::vector<std::string> hidden_category_names = list_category_names(dictionary_hidden_key);
    const std::vector<std::string> hidden_number_names = list_number_names(dictionary_hidden_key);
    const std::size_t input_count = 1 + knob_count + input_category_names.size() + input_number_names.size();
    std::vector<float> loss_weights(input_count, 0.0f);
    std::vector<std::string> hidden_names = hidden_category_names;
    for (const std::string& number_name : hidden_number_names) hidden_names.push_back(number_name);
    // Every hidden field but the speed.
    const std::size_t other_field_count = hidden_names.size() - 1;
    const float other_field_weight = other_fields_loss_weight / static_cast<float>(other_field_count);
    for (const std::string& hidden_name : hidden_names) {
      const bool is_speed = hidden_name == speed_field_name;
      const float loss_weight = is_speed ? speed_loss_weight : other_field_weight;
      loss_weights.push_back(loss_weight);
    }
    return loss_weights;
  }

  /// Returns how many rows the category head has: one for each value of each hidden category, its hidden token aside.
  std::size_t count_category_rows() const {
    const std::vector<std::string> category_names = list_category_names(dictionary_hidden_key);
    std::size_t category_row_count = 0;
    for (const std::string& category_name : category_names) {
      const std::vector<std::string> value_names = list_category_value_names(category_name);
      category_row_count += value_names.size();
    }
    return category_row_count;
  }

  /// Returns each number's mean and spread over some rows, after log2(1 + number), by its name. Only the rows that know
  /// the number count; a number no row knows, or one that never moves, gets spread 1, so it goes in unscaled.
  ///
  ///   kernel_setting_rows   the rows, the first training batch's
  std::map<std::string, NumberStatistic> make_number_statistics(const std::vector<KernelSettingRow>& kernel_setting_rows) const {
    const std::vector<std::string> input_number_names = list_number_names(dictionary_input_key);
    const std::vector<std::string> hidden_number_names = list_number_names(dictionary_hidden_key);
    std::vector<std::string> number_names = input_number_names;
    for (const std::string& number_name : hidden_number_names) number_names.push_back(number_name);
    std::map<std::string, NumberStatistic> number_statistics;
    for (const std::string& number_name : number_names) {
      const NumberStatistic number_statistic = make_number_statistic(kernel_setting_rows, number_name);
      number_statistics[number_name] = number_statistic;
    }
    return number_statistics;
  }

  /// Returns one number's mean and spread over the rows that know it, after log2(1 + number).
  ///
  ///   kernel_setting_rows   the rows
  ///   number_name           the number's name in dictionary.json
  static NumberStatistic make_number_statistic(const std::vector<KernelSettingRow>& kernel_setting_rows, const std::string& number_name) {
    double sum = 0.0;
    double squared_sum = 0.0;
    std::size_t known_count = 0;
    for (const KernelSettingRow& kernel_setting_row : kernel_setting_rows) {
      const bool is_known = kernel_setting_row.has_number_value(number_name);
      if (!is_known) continue;
      const double number_value = kernel_setting_row.get_number_value(number_name);
      const double number_log2 = std::log2(1.0 + number_value);
      sum += number_log2;
      squared_sum += number_log2 * number_log2;
      ++known_count;
    }
    NumberStatistic number_statistic;
    if (known_count == 0) return number_statistic;
    const double count = static_cast<double>(known_count);
    const double mean = sum / count;
    const double variance = squared_sum / count - mean * mean;
    // A number that is the same in every row, such as the GPU's SM count, has no spread to divide by.
    const double spread = variance > 0.0 ? std::sqrt(variance) : 1.0;
    number_statistic.set_mean(static_cast<float>(mean));
    number_statistic.set_spread(static_cast<float>(spread));
    return number_statistic;
  }

  /// Returns a number as the model takes it: (log2(1 + number) - mean) / spread. log2, so a number twice as large moves
  /// the same step whatever its size.
  ///
  ///   number_value       the number
  ///   number_statistic   its mean and spread
  static float normalize_number(double number_value, const NumberStatistic& number_statistic) {
    const float number_log2 = static_cast<float>(std::log2(1.0 + number_value));
    const float mean = number_statistic.get_mean();
    const float spread = number_statistic.get_spread();
    return (number_log2 - mean) / spread;
  }

  /// Returns the names of the categories on one side of dictionary.json, in its order.
  ///
  ///   side_key   dictionary_input_key or dictionary_hidden_key
  std::vector<std::string> list_category_names(const char* side_key) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& categories_json = dictionary.at(dictionary_categories_key);
    const nlohmann::ordered_json& side_json = categories_json.at(side_key);
    std::vector<std::string> category_names;
    for (auto category_place = side_json.begin(); category_place != side_json.end(); ++category_place) {
      const std::string& category_name = category_place.key();
      category_names.push_back(category_name);
    }
    return category_names;
  }

  /// Returns the names of the numbers on one side of dictionary.json, every group's one after another, in its order.
  ///
  ///   side_key   dictionary_input_key or dictionary_hidden_key
  std::vector<std::string> list_number_names(const char* side_key) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& numbers_json = dictionary.at(dictionary_numbers_key);
    const nlohmann::ordered_json& side_json = numbers_json.at(side_key);
    std::vector<std::string> number_names;
    for (const nlohmann::ordered_json& group_json : side_json) {
      for (auto number_place = group_json.begin(); number_place != group_json.end(); ++number_place) {
        const std::string& number_name = number_place.key();
        number_names.push_back(number_name);
      }
    }
    return number_names;
  }

  /// Returns a hidden category's value names, its hidden token aside, in dictionary.json's order.
  ///
  ///   category_name   the category's name
  std::vector<std::string> list_category_value_names(const std::string& category_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& categories_json = dictionary.at(dictionary_categories_key);
    const nlohmann::ordered_json& side_json = categories_json.at(dictionary_hidden_key);
    const nlohmann::ordered_json& category_json = side_json.at(category_name);
    std::vector<std::string> value_names;
    for (auto value_place = category_json.begin(); value_place != category_json.end(); ++value_place) {
      const std::string& value_name = value_place.key();
      const bool is_hidden_token = value_name == hidden_value_text;
      if (!is_hidden_token) value_names.push_back(value_name);
    }
    return value_names;
  }

  /// Returns a hidden category's value's row in the category head: the hidden categories' values, one after another in
  /// dictionary.json's order.
  ///
  ///   category_name   the category's name
  ///   value_name      the value's name
  int find_category_row(const std::string& category_name, const std::string& value_name) const {
    const std::vector<std::string> category_names = list_category_names(dictionary_hidden_key);
    int category_row = 0;
    for (const std::string& listed_category_name : category_names) {
      const std::vector<std::string> value_names = list_category_value_names(listed_category_name);
      for (const std::string& listed_value_name : value_names) {
        const bool is_found = listed_category_name == category_name && listed_value_name == value_name;
        if (is_found) return category_row;
        ++category_row;
      }
    }
    throw Error(error_message::not_found, category_name, value_name, default_dictionary_path);
  }

  /// Returns the token id of one category's value.
  ///
  ///   side_key        dictionary_input_key or dictionary_hidden_key
  ///   category_name   the category's name
  ///   value_name      the value's name; hidden_value_text for its hidden token
  int find_category_token_id(const char* side_key, const std::string& category_name, const std::string& value_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& categories_json = dictionary.at(dictionary_categories_key);
    const nlohmann::ordered_json& side_json = categories_json.at(side_key);
    const nlohmann::ordered_json& category_json = side_json.at(category_name);
    const nlohmann::ordered_json& token_json = category_json.at(value_name);
    return token_json.get<int>();
  }

  /// Returns the token id of one number, whichever of its side's groups holds it.
  ///
  ///   side_key      dictionary_input_key or dictionary_hidden_key
  ///   number_name   the number's name
  int find_number_token_id(const char* side_key, const std::string& number_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& numbers_json = dictionary.at(dictionary_numbers_key);
    const nlohmann::ordered_json& side_json = numbers_json.at(side_key);
    for (const nlohmann::ordered_json& group_json : side_json) {
      const bool is_in_group = group_json.contains(number_name);
      if (!is_in_group) continue;
      const nlohmann::ordered_json& token_json = group_json.at(number_name);
      return token_json.get<int>();
    }
    throw Error(error_message::not_found, number_name, default_dictionary_path);
  }

  /// Returns how many token ids there are, 0 included: the dictionary's largest token id + 1.
  ///
  ///   dictionary   dictionary.json as it is in the file
  static int count_vocab_size(const nlohmann::ordered_json& dictionary) {
    const int largest_token_id = find_largest_token_id(dictionary);
    return largest_token_id + 1;
  }

  /// Returns the largest token id in a part of the dictionary, looking inside each group it holds.
  ///
  ///   part_json   a part of dictionary.json: token ids, or groups of them
  static int find_largest_token_id(const nlohmann::ordered_json& part_json) {
    int largest_token_id = 0;
    for (const nlohmann::ordered_json& entry_json : part_json) {
      // A knob, a category, a group of numbers or a side of them holds token ids; a kernel or a number is one.
      int token_id = 0;
      if (entry_json.is_object()) {
        token_id = find_largest_token_id(entry_json);
      } else {
        token_id = entry_json.get<int>();
      }
      if (token_id > largest_token_id) largest_token_id = token_id;
    }
    return largest_token_id;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_TOKENIZER_H
