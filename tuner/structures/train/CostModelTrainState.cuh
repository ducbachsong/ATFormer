// CostModelTrainState.cuh: the cost model as training holds it: its parameters, their gradients and AdamW's state.
#ifndef TUNER_STRUCTURES_TRAIN_COST_MODEL_TRAIN_STATE_CUH
#define TUNER_STRUCTURES_TRAIN_COST_MODEL_TRAIN_STATE_CUH

#include "../cost_model/CostModelParameters.cuh"
#include "CostModelAdamWState.cuh"

namespace tuner {

/// The model as training holds it: its parameters, their gradients and AdamW's state. AdamW's states hold the model's
/// own tensors (a copied Tensor shares its memory), so each AdamW step moves the parameters the forward reads.
class CostModelTrainState {
 private:
  CostModelParameters cost_model_parameters_;  // The parameters.
  CostModelParameters gradients_;  // The gradients, each the shape of its parameter.
  CostModelAdamWState cost_model_adamw_state_;  // AdamW's state for each of the model's tensors.

 public:
  const CostModelParameters& get_cost_model_parameters() const { return cost_model_parameters_; }
  void set_cost_model_parameters(const CostModelParameters& cost_model_parameters) { cost_model_parameters_ = cost_model_parameters; }
  const CostModelParameters& get_gradients() const { return gradients_; }
  void set_gradients(const CostModelParameters& gradients) { gradients_ = gradients; }
  const CostModelAdamWState& get_cost_model_adamw_state() const { return cost_model_adamw_state_; }
  void set_cost_model_adamw_state(const CostModelAdamWState& cost_model_adamw_state) { cost_model_adamw_state_ = cost_model_adamw_state; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_COST_MODEL_TRAIN_STATE_CUH
