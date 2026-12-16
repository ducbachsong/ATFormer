// Tokenizer.h: turns what is known about a kernel's settings into the model's rows, using dictionary.json.
//
// A row is one token for the kernel, one for each knob, then one for each category and number dictionary.json names:
// first those known before a run, then those known only after one. A row can hide any knob but the sizes, and any
// field: what it hides goes in as its hidden token, whose id says which knob or field it is and nothing of its value,
// and so does a field the setting has no value for. A shown knob or category goes in as its value's token id; a size
// and a shown number go in as their token id with their value, normalized. At a hidden knob the row also holds where
// its knob's values sit among the category head's rows, and its real value, which the model's choice there is compared
// with.
#ifndef TUNER_STRUCTURES_COST_MODEL_TOKENIZER_H
#define TUNER_STRUCTURES_COST_MODEL_TOKENIZER_H

#include <cmath>
#include <cstddef>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../../config.h"
#include "../Error.h"
#include "../run/KernelSetting.h"
#include "../run/KernelSettingRow.h"
#include "NumberStatistic.h"
#include "RowToken.h"
#include "../../../third_party/json.hpp"

namespace tuner {

/// Turns settings, and what is known about them, into rows of tokens: each token's id and value, and at each hidden
/// knob its knob's rows in the category head and its real value.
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

  /// Returns one setting's token ids, in the setting's order, every knob shown: a size's one token id, or the token id
  /// of the value of a knob read by its value.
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
    std::vector<float> token_values;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      const bool is_size = is_size_knob(knob_name);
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

  /// Returns one setting's row of tokens: the kernel, the knobs, the categories and numbers known before a run, then
  /// those known only after one, with the knobs and fields named hidden going in as their hidden tokens.
  ///
  ///   kernel_name          the kernel's name in dictionary.json
  ///   knob_names           the knobs' names, as the settings file's first line gives them
  ///   kernel_setting_row   the setting and what is known about it
  ///   number_statistics    each number's mean and spread, by its name, as make_number_statistics gives them
  ///   hidden_knob_names    the knobs the row hides; never a size
  ///   hidden_field_names   the categories and numbers the row hides
  std::vector<RowToken> convert_row_to_tokens(const std::string& kernel_name, const std::vector<std::string>& knob_names, const KernelSettingRow& kernel_setting_row, const std::map<std::string, NumberStatistic>& number_statistics, const std::set<std::string>& hidden_knob_names, const std::set<std::string>& hidden_field_names) const {
    std::vector<RowToken> row_tokens;
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& kernels_json = dictionary.at(dictionary_kernel_key);
    const nlohmann::ordered_json& kernel_token_json = kernels_json.at(kernel_name);
    const int kernel_token_id = kernel_token_json.get<int>();
    RowToken kernel_row_token;
    kernel_row_token.set_token_id(kernel_token_id);
    row_tokens.push_back(kernel_row_token);

    const KernelSetting& kernel_setting = kernel_setting_row.get_kernel_setting();
    add_knob_tokens(row_tokens, knob_names, kernel_setting, hidden_knob_names);
    add_category_tokens(row_tokens, dictionary_input_key, kernel_setting_row, hidden_field_names);
    add_number_tokens(row_tokens, dictionary_input_key, kernel_setting_row, number_statistics, hidden_field_names);
    add_category_tokens(row_tokens, dictionary_hidden_key, kernel_setting_row, hidden_field_names);
    add_number_tokens(row_tokens, dictionary_hidden_key, kernel_setting_row, number_statistics, hidden_field_names);
    return row_tokens;
  }

  /// Adds a token for each knob: a shown knob's value's token id, with a size's normalized value; a hidden knob's hidden
  /// token id, with its knob's rows in the category head and its real value's row.
  ///
  ///   row_tokens          the row so far; written
  ///   knob_names          the knobs' names, in the order the setting gives their values
  ///   kernel_setting      the setting
  ///   hidden_knob_names   the knobs the row hides
  void add_knob_tokens(std::vector<RowToken>& row_tokens, const std::vector<std::string>& knob_names, const KernelSetting& kernel_setting, const std::set<std::string>& hidden_knob_names) const {
    const std::vector<int>& knob_values = kernel_setting.get_knob_values();
    const std::vector<int> knob_token_ids = convert_setting_to_token_ids(knob_names, knob_values);
    const std::vector<float> knob_token_values = convert_setting_to_token_values(knob_names, knob_values);
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      RowToken row_token;
      const bool is_hidden = hidden_knob_names.count(knob_name) > 0;
      if (!is_hidden) {
        const int knob_token_id = knob_token_ids[knob_index];
        const float knob_token_value = knob_token_values[knob_index];
        row_token.set_token_id(knob_token_id);
        row_token.set_token_value(knob_token_value);
        row_tokens.push_back(row_token);
        continue;
      }
      const int hidden_token_id = find_knob_token_id(knob_name, hidden_value_text);
      const int first_category_row = find_first_category_row(knob_name);
      const std::vector<std::string> value_names = list_knob_value_names(knob_name);
      const int category_row_count = static_cast<int>(value_names.size());
      const int knob_value = knob_values[knob_index];
      const std::string value_text = std::to_string(knob_value);
      const int real_category_row = find_category_row(knob_name, value_text);
      row_token.set_token_id(hidden_token_id);
      row_token.set_first_category_row(first_category_row);
      row_token.set_category_row_count(category_row_count);
      row_token.set_real_category_row(real_category_row);
      row_token.set_has_real_category(true);
      row_tokens.push_back(row_token);
    }
  }

  /// Adds a token for each category on one side of dictionary.json: its value's token id when the row shows it, and its
  /// hidden token's id when the row hides it or the setting has no value for it.
  ///
  ///   row_tokens           the row so far; written
  ///   side_key             dictionary_input_key or dictionary_hidden_key
  ///   kernel_setting_row   the setting and what is known about it
  ///   hidden_field_names   the categories and numbers the row hides
  void add_category_tokens(std::vector<RowToken>& row_tokens, const char* side_key, const KernelSettingRow& kernel_setting_row, const std::set<std::string>& hidden_field_names) const {
    const std::vector<std::string> category_names = list_category_names(side_key);
    for (const std::string& category_name : category_names) {
      const bool is_known = kernel_setting_row.has_category_value(category_name);
      const bool is_hidden = hidden_field_names.count(category_name) > 0;
      const bool is_shown = is_known && !is_hidden;
      const std::string value_name = is_shown ? kernel_setting_row.get_category_value(category_name) : hidden_value_text;
      const int token_id = find_category_token_id(side_key, category_name, value_name);
      RowToken row_token;
      row_token.set_token_id(token_id);
      row_tokens.push_back(row_token);
    }
  }

  /// Adds a token for each number on one side of dictionary.json: its value's token id, with its normalized value, when
  /// the row shows it, and its hidden token's id when the row hides it or the setting has no value for it.
  ///
  ///   row_tokens           the row so far; written
  ///   side_key             dictionary_input_key or dictionary_hidden_key
  ///   kernel_setting_row   the setting and what is known about it
  ///   number_statistics    each number's mean and spread, by its name
  ///   hidden_field_names   the categories and numbers the row hides
  void add_number_tokens(std::vector<RowToken>& row_tokens, const char* side_key, const KernelSettingRow& kernel_setting_row, const std::map<std::string, NumberStatistic>& number_statistics, const std::set<std::string>& hidden_field_names) const {
    const std::vector<std::string> number_names = list_number_names(side_key);
    for (const std::string& number_name : number_names) {
      const bool is_known = kernel_setting_row.has_number_value(number_name);
      const bool is_hidden = hidden_field_names.count(number_name) > 0;
      const bool is_shown = is_known && !is_hidden;
      RowToken row_token;
      if (!is_shown) {
        const int hidden_token_id = find_number_token_id(side_key, number_name, hidden_value_text);
        row_token.set_token_id(hidden_token_id);
        row_tokens.push_back(row_token);
        continue;
      }
      const int token_id = find_number_token_id(side_key, number_name, number_value_key);
      const double number_value = kernel_setting_row.get_number_value(number_name);
      const NumberStatistic& number_statistic = number_statistics.at(number_name);
      const float token_value = normalize_number(number_value, number_statistic);
      row_token.set_token_id(token_id);
      row_token.set_token_value(token_value);
      row_tokens.push_back(row_token);
    }
  }

  /// Returns the names of a row's fields after the kernel and the knobs, in the row's order: the categories known before
  /// a run, the numbers known before a run, the categories known only after one, then the numbers known only after one.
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

  /// Returns the knobs a row can hide, in the setting's order: every knob read by its value. The sizes are always shown:
  /// they are the shape the model writes a setting for.
  ///
  ///   knob_names   the knobs' names, in the order the setting gives their values
  std::vector<std::string> list_fillable_knob_names(const std::vector<std::string>& knob_names) const {
    std::vector<std::string> fillable_knob_names;
    for (const std::string& knob_name : knob_names) {
      const bool is_size = is_size_knob(knob_name);
      if (!is_size) fillable_knob_names.push_back(knob_name);
    }
    return fillable_knob_names;
  }

  /// Returns whether a knob is a size, which dictionary.json gives one token id, not one for each value.
  ///
  ///   knob_name   the knob's name
  bool is_size_knob(const std::string& knob_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
    return knob_json.is_number();
  }

  /// Returns how many rows the category head has: one for each value of each knob read by its value, its hidden token
  /// aside.
  std::size_t count_category_rows() const {
    const std::vector<std::string> knob_names = list_dictionary_value_knob_names();
    std::size_t category_row_count = 0;
    for (const std::string& knob_name : knob_names) {
      const std::vector<std::string> value_names = list_knob_value_names(knob_name);
      category_row_count += value_names.size();
    }
    return category_row_count;
  }

  /// Returns every knob dictionary.json reads by its value, in its order: the knobs whose values are the category head's
  /// rows.
  std::vector<std::string> list_dictionary_value_knob_names() const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    std::vector<std::string> knob_names;
    for (auto knob_place = knobs_json.begin(); knob_place != knobs_json.end(); ++knob_place) {
      const std::string& knob_name = knob_place.key();
      const bool is_size = is_size_knob(knob_name);
      if (!is_size) knob_names.push_back(knob_name);
    }
    return knob_names;
  }

  /// Returns a knob's value names, its hidden token aside, in dictionary.json's order.
  ///
  ///   knob_name   the knob's name; not a size
  std::vector<std::string> list_knob_value_names(const std::string& knob_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
    std::vector<std::string> value_names;
    for (auto value_place = knob_json.begin(); value_place != knob_json.end(); ++value_place) {
      const std::string& value_name = value_place.key();
      const bool is_hidden_token = value_name == hidden_value_text;
      if (!is_hidden_token) value_names.push_back(value_name);
    }
    return value_names;
  }

  /// Returns the category head's row of a knob's first value: the knobs' values, one knob's after another's in
  /// dictionary.json's order.
  ///
  ///   knob_name   the knob's name; not a size
  int find_first_category_row(const std::string& knob_name) const {
    const std::vector<std::string> knob_names = list_dictionary_value_knob_names();
    int category_row = 0;
    for (const std::string& listed_knob_name : knob_names) {
      const bool is_found = listed_knob_name == knob_name;
      if (is_found) return category_row;
      const std::vector<std::string> value_names = list_knob_value_names(listed_knob_name);
      category_row += static_cast<int>(value_names.size());
    }
    throw Error(error_message::not_found, knob_name, default_dictionary_path);
  }

  /// Returns a knob's value's row in the category head.
  ///
  ///   knob_name    the knob's name; not a size
  ///   value_name   the value, as dictionary.json writes it
  int find_category_row(const std::string& knob_name, const std::string& value_name) const {
    const int first_category_row = find_first_category_row(knob_name);
    const std::vector<std::string> value_names = list_knob_value_names(knob_name);
    for (std::size_t value_index = 0; value_index < value_names.size(); ++value_index) {
      const std::string& listed_value_name = value_names[value_index];
      const bool is_found = listed_value_name == value_name;
      if (is_found) return first_category_row + static_cast<int>(value_index);
    }
    throw Error(error_message::not_found, knob_name, value_name, default_dictionary_path);
  }

  /// Returns the knob value a row of the category head stands for.
  ///
  ///   knob_name      the knob's name; not a size
  ///   category_row   one of its values' rows
  int find_knob_value(const std::string& knob_name, int category_row) const {
    const int first_category_row = find_first_category_row(knob_name);
    const std::vector<std::string> value_names = list_knob_value_names(knob_name);
    const std::size_t value_index = static_cast<std::size_t>(category_row - first_category_row);
    const std::string& value_name = value_names.at(value_index);
    return std::stoi(value_name);
  }

  /// Returns the token id of one of a knob's values, or of its hidden token.
  ///
  ///   knob_name    the knob's name; not a size
  ///   value_name   the value, as dictionary.json writes it; hidden_value_text for its hidden token
  int find_knob_token_id(const std::string& knob_name, const std::string& value_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
    const nlohmann::ordered_json& token_json = knob_json.at(value_name);
    return token_json.get<int>();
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

  /// Returns the token id of one number, the one that goes in with its value or its hidden token, whichever of its
  /// side's groups holds it.
  ///
  ///   side_key      dictionary_input_key or dictionary_hidden_key
  ///   number_name   the number's name
  ///   token_name    number_value_key for the token that goes in with its value; hidden_value_text for its hidden token
  int find_number_token_id(const char* side_key, const std::string& number_name, const std::string& token_name) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& numbers_json = dictionary.at(dictionary_numbers_key);
    const nlohmann::ordered_json& side_json = numbers_json.at(side_key);
    for (const nlohmann::ordered_json& group_json : side_json) {
      const bool is_in_group = group_json.contains(number_name);
      if (!is_in_group) continue;
      const nlohmann::ordered_json& number_json = group_json.at(number_name);
      const nlohmann::ordered_json& token_json = number_json.at(token_name);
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
      // A knob, a category, a number, a group of numbers or a side of them holds token ids; a kernel or a size is one.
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
