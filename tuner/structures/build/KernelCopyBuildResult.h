// KernelCopyBuildResult.h: how the build of one copy of a kernel ended, and how far the whole build had come by then.
#ifndef TUNER_STRUCTURES_BUILD_KERNEL_COPY_BUILD_RESULT_H
#define TUNER_STRUCTURES_BUILD_KERNEL_COPY_BUILD_RESULT_H

#include <cstddef>

namespace tuner {

/// How the build of one copy of a kernel ended: its exit code and how long nvcc took, with how many copies had
/// finished by then and how long the whole build had run.
class KernelCopyBuildResult {
 private:
  std::size_t copy_index_ = 0;  // The copy's place in the build's order of copies.
  int exit_code_ = 0;  // What nvcc returned: 0 when it built the copy.
  double build_seconds_ = 0.0;  // How long nvcc took to build the copy.
  std::size_t finished_count_ = 0;  // How many copies had finished when this one did, this one included.
  std::size_t copy_count_ = 0;  // How many copies the whole build has.
  double elapsed_seconds_ = 0.0;  // How long the whole build had run when this copy finished.

 public:
  std::size_t get_copy_index() const { return copy_index_; }
  void set_copy_index(std::size_t copy_index) { copy_index_ = copy_index; }
  int get_exit_code() const { return exit_code_; }
  void set_exit_code(int exit_code) { exit_code_ = exit_code; }
  double get_build_seconds() const { return build_seconds_; }
  void set_build_seconds(double build_seconds) { build_seconds_ = build_seconds; }
  std::size_t get_finished_count() const { return finished_count_; }
  void set_finished_count(std::size_t finished_count) { finished_count_ = finished_count; }
  std::size_t get_copy_count() const { return copy_count_; }
  void set_copy_count(std::size_t copy_count) { copy_count_ = copy_count; }
  double get_elapsed_seconds() const { return elapsed_seconds_; }
  void set_elapsed_seconds(double elapsed_seconds) { elapsed_seconds_ = elapsed_seconds; }

  /// Returns whether nvcc built the copy.
  bool has_built() const { return exit_code_ == 0; }

  /// Returns how many more seconds the whole build should take, at the pace it has kept so far.
  double estimate_seconds_left() const {
    // The pace is measured on the clock, not summed over the copies, so it already counts the copies that build at
    // the same time on different cores.
    const double seconds_per_copy = elapsed_seconds_ / static_cast<double>(finished_count_);
    const std::size_t copies_left = copy_count_ - finished_count_;
    return seconds_per_copy * static_cast<double>(copies_left);
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_BUILD_KERNEL_COPY_BUILD_RESULT_H
