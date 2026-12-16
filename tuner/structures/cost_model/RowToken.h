// RowToken.h: one token of a setting's row, as the model reads it and as its loss is worked out.
#ifndef TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H
#define TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H

namespace tuner {

/// One token of a setting's row: what the model reads there, and, at a hidden field, the real value the model's
/// prediction there is compared with.
class RowToken {
 private:
  int token_id_ = 0;  // The token's id in dictionary.json.
  float token_value_ = 0.0f;  // A number's normalized value; 0 for a token whose id says it all, and at a hidden field.
  float real_value_ = 0.0f;  // At a hidden number: its real value, normalized as an input number is.
  bool has_real_value_ = false;  // Whether the token is a hidden number whose real value is known.
  int real_category_row_ = 0;  // At a hidden category: its real value's row in the category head.
  bool has_real_category_ = false;  // Whether the token is a hidden category whose real value is known.

 public:
  int get_token_id() const { return token_id_; }
  void set_token_id(int token_id) { token_id_ = token_id; }
  float get_token_value() const { return token_value_; }
  void set_token_value(float token_value) { token_value_ = token_value; }
  float get_real_value() const { return real_value_; }
  void set_real_value(float real_value) { real_value_ = real_value; }
  bool has_real_value() const { return has_real_value_; }
  void set_has_real_value(bool has_real_value) { has_real_value_ = has_real_value; }
  int get_real_category_row() const { return real_category_row_; }
  void set_real_category_row(int real_category_row) { real_category_row_ = real_category_row; }
  bool has_real_category() const { return has_real_category_; }
  void set_has_real_category(bool has_real_category) { has_real_category_ = has_real_category; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_ROW_TOKEN_H
