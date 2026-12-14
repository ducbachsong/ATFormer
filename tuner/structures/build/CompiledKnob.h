// CompiledKnob.h: a knob built into the kernel, so each of its values needs its own build.
#ifndef TUNER_STRUCTURES_BUILD_COMPILED_KNOB_H
#define TUNER_STRUCTURES_BUILD_COMPILED_KNOB_H

#include <cstddef>
#include <string>
#include <vector>

#include "../Enums.h"
#include "KernelBuildConfig.h"
#include "Knob.h"

namespace tuner {

/// A knob built into the kernel: a knob whose run type is compiled.
class CompiledKnob : public Knob {
 public:
  /// Returns the kernel's compiled knobs, in kernels_build_config.json's order: only they make a build, since a
  /// launched knob's value is given when the kernel runs, not when it is built.
  ///
  ///   kernel_build_config   the kernel, for its knobs
  static std::vector<CompiledKnob> get_compiled_knobs(const KernelBuildConfig& kernel_build_config) {
    const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
    std::vector<CompiledKnob> compiled_knobs;
    for (const Knob& knob : knobs) {
      const RunType run_type = knob.get_run_type();
      if (run_type != RunType::compiled) continue;
      const std::string& knob_name = knob.get_name();
      const std::vector<int>& knob_values = knob.get_values();
      CompiledKnob compiled_knob;
      compiled_knob.set_name(knob_name);
      compiled_knob.set_values(knob_values);
      compiled_knob.set_run_type(run_type);
      compiled_knobs.push_back(compiled_knob);
    }
    return compiled_knobs;
  }

  /// Returns the names of the kernel's compiled knobs, in kernels_build_config.json's order.
  ///
  ///   kernel_build_config   the kernel, for its knobs
  static std::vector<std::string> get_compiled_knob_names(const KernelBuildConfig& kernel_build_config) {
    const std::vector<CompiledKnob> compiled_knobs = get_compiled_knobs(kernel_build_config);
    std::vector<std::string> compiled_knob_names;
    for (const CompiledKnob& compiled_knob : compiled_knobs) {
      const std::string& knob_name = compiled_knob.get_name();
      compiled_knob_names.push_back(knob_name);
    }
    return compiled_knob_names;
  }

  /// Returns how many combinations of the compiled knobs' values there are: the product of their lists' lengths.
  ///
  ///   compiled_knobs   the kernel's compiled knobs, as get_compiled_knobs gives them
  static std::size_t count_compiled_combinations(const std::vector<CompiledKnob>& compiled_knobs) {
    std::size_t combination_count = 1;
    for (const CompiledKnob& compiled_knob : compiled_knobs) {
      const std::vector<int>& knob_values = compiled_knob.get_values();
      combination_count *= knob_values.size();
    }
    return combination_count;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_COMPILED_KNOB_H
