// RowToken.h: one token of a setting's row, as the model reads it and as its loss is worked out.
#ifndef TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H
#define TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H

namespace tuner {

/// One token of a setting's row: what the model reads there, and, at a hidden knob, the knob's values among the category
/// head's rows and its real value, which the model's choice there is compared with.
class RowToken {
 private:
  int token_id_ = 0;  // The token's id in dictionary.json.
  float token_value_ = 0.0f;  // A size's or a shown number's normalized value; 0 for a token whose id says it all.
  int first_category_row_ = 0;  // At a hidden knob: the category head's row of the knob's first value.
  int category_row_count_ = 0;  // At a hidden knob: how many values the knob has, its rows one after another.
  int real_category_row_ = 0;  // At a hidden knob: its real value's row in the category head.
  bool has_real_category_ = false;  // Whether the token is a hidden knob, with its knob's rows and its real value.

 public:
  int get_token_id() const { return token_id_; }
  void set_token_id(int token_id) { token_id_ = token_id; }
  float get_token_value() const { return token_value_; }
  void set_token_value(float token_value) { token_value_ = token_value; }
  int get_first_category_row() const { return first_category_row_; }
  void set_first_category_row(int first_category_row) { first_category_row_ = first_category_row; }
  int get_category_row_count() const { return category_row_count_; }
  void set_category_row_count(int category_row_count) { category_row_count_ = category_row_count; }
  int get_real_category_row() const { return real_category_row_; }
  void set_real_category_row(int real_category_row) { real_category_row_ = real_category_row; }
  bool has_real_category() const { return has_real_category_; }
  void set_has_real_category(bool has_real_category) { has_real_category_ = has_real_category; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H
