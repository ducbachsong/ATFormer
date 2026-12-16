// CompiledFunction.h: what ptxas reported for one kernel function of a built copy.
#ifndef TUNER_STRUCTURES_BUILD_COMPILED_FUNCTION_H
#define TUNER_STRUCTURES_BUILD_COMPILED_FUNCTION_H

#include <string>

namespace tuner {

/// What ptxas reported for one kernel function of a built copy, as its -v flag prints it into the copy's log.
class CompiledFunction {
 private:
  std::string name_;  // The function's name, as ptxas writes it.
  double registers_per_thread_ = 0.0;  // The registers each thread uses.
  double stack_frame_bytes_ = 0.0;  // Each thread's stack, in local memory.
  double spill_store_bytes_ = 0.0;  // The bytes each thread writes to local memory for registers it ran out of.
  double spill_load_bytes_ = 0.0;  // The bytes each thread reads back from there.
  double static_shared_bytes_ = 0.0;  // The shared memory each block takes, as the code declares it.
  double constant_memory_bytes_ = 0.0;  // The constant memory of the function's own bank, its parameters among it.

 public:
  const std::string& get_name() const { return name_; }
  void set_name(const std::string& name) { name_ = name; }
  double get_registers_per_thread() const { return registers_per_thread_; }
  void set_registers_per_thread(double registers_per_thread) { registers_per_thread_ = registers_per_thread; }
  double get_stack_frame_bytes() const { return stack_frame_bytes_; }
  void set_stack_frame_bytes(double stack_frame_bytes) { stack_frame_bytes_ = stack_frame_bytes; }
  double get_spill_store_bytes() const { return spill_store_bytes_; }
  void set_spill_store_bytes(double spill_store_bytes) { spill_store_bytes_ = spill_store_bytes; }
  double get_spill_load_bytes() const { return spill_load_bytes_; }
  void set_spill_load_bytes(double spill_load_bytes) { spill_load_bytes_ = spill_load_bytes; }
  double get_static_shared_bytes() const { return static_shared_bytes_; }
  void set_static_shared_bytes(double static_shared_bytes) { static_shared_bytes_ = static_shared_bytes; }
  double get_constant_memory_bytes() const { return constant_memory_bytes_; }
  void set_constant_memory_bytes(double constant_memory_bytes) { constant_memory_bytes_ = constant_memory_bytes; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_COMPILED_FUNCTION_H
