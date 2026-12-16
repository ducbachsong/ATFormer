// NumberStatistic.h: how one of dictionary.json's numbers is normalized before it goes into the model.
#ifndef TUNER_STRUCTURES_COST_MODEL_NUMBER_STATISTIC_H
#define TUNER_STRUCTURES_COST_MODEL_NUMBER_STATISTIC_H

namespace tuner {

/// The mean and the spread of one number over the first training batch, after log2(1 + number): the number goes in as
/// (log2(1 + number) - mean) / spread.
class NumberStatistic {
 private:
  float mean_ = 0.0f;  // The mean of log2(1 + number).
  float spread_ = 1.0f;  // The standard deviation of log2(1 + number); 1 when the number never moved.

 public:
  float get_mean() const { return mean_; }
  void set_mean(float mean) { mean_ = mean; }
  float get_spread() const { return spread_; }
  void set_spread(float spread) { spread_ = spread; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_NUMBER_STATISTIC_H
