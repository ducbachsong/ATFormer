// KernelSettingRow.h: everything known about one setting before it becomes the model's tokens: the setting itself, and
// each category and number dictionary.json names that was measured or worked out for it.
#ifndef TUNER_STRUCTURES_RUN_KERNEL_SETTING_ROW_H
#define TUNER_STRUCTURES_RUN_KERNEL_SETTING_ROW_H

#include <map>
#include <string>

#include "KernelSetting.h"

namespace tuner {

/// Everything known about one setting: its knobs' values, and each category and number known for it, by its name in
/// dictionary.json. A field with no value was not measured: the setting's copy was not built, or its run failed.
class KernelSettingRow {
 private:
  KernelSetting kernel_setting_;  // The setting, one value for each knob.
  std::map<std::string, double> number_values_;  // Each number known for the setting, by its name.
  std::map<std::string, std::string> category_values_;  // Each category known for the setting: its value's name.

 public:
  const KernelSetting& get_kernel_setting() const { return kernel_setting_; }
  void set_kernel_setting(const KernelSetting& kernel_setting) { kernel_setting_ = kernel_setting; }
  const std::map<std::string, double>& get_number_values() const { return number_values_; }
  void set_number_values(const std::map<std::string, double>& number_values) { number_values_ = number_values; }
  const std::map<std::string, std::string>& get_category_values() const { return category_values_; }
  void set_category_values(const std::map<std::string, std::string>& category_values) { category_values_ = category_values; }
  double get_number_value(const std::string& number_name) const { return number_values_.at(number_name); }
  void set_number_value(const std::string& number_name, double number_value) { number_values_[number_name] = number_value; }
  const std::string& get_category_value(const std::string& category_name) const { return category_values_.at(category_name); }
  void set_category_value(const std::string& category_name, const std::string& value_name) { category_values_[category_name] = value_name; }

  /// Returns whether the number with this name is known for the setting.
  ///
  ///   number_name   the number's name in dictionary.json
  bool has_number_value(const std::string& number_name) const {
    const std::size_t found_count = number_values_.count(number_name);
    return found_count > 0;
  }

  /// Returns whether the category with this name is known for the setting.
  ///
  ///   category_name   the category's name in dictionary.json
  bool has_category_value(const std::string& category_name) const {
    const std::size_t found_count = category_values_.count(category_name);
    return found_count > 0;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_KERNEL_SETTING_ROW_H
