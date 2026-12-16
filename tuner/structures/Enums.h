// Enums.h: every enum class the tuner uses, side by side.
#ifndef TUNER_STRUCTURES_ENUMS_H
#define TUNER_STRUCTURES_ENUMS_H

namespace tuner {

/// Whether a knob is built into the kernel, so each new value needs its own nvcc build, or given to it when it is
/// launched, so a new value runs without building again.
enum class RunType { compiled, launched };

/// Which copies of the kernel the builder builds: one for every combination of the compiled knobs' values, or one for
/// each combination the data set's settings use.
enum class BuildMode { all, data_set };

/// How a setting's run ended, as the dictionary's status names it. crashed: the run broke its process's CUDA context,
/// or the worker that ran it stopped answering. too_slow is no status in the dictionary: such a setting is skipped.
enum class RunStatus { not_run, ran, compile_failed, launch_failed, too_slow, crashed };

}  // namespace tuner

#endif  // TUNER_STRUCTURES_ENUMS_H
