// TimingWorker.h: a worker as the training program sees it: the process that times or profiles settings, and the
// pipes the two talk through.
#ifndef TUNER_STRUCTURES_RUN_TIMING_WORKER_H
#define TUNER_STRUCTURES_RUN_TIMING_WORKER_H

#include <string>
#include <vector>

namespace tuner {

// What a worker's process id and pipe ends hold when no worker runs: no process or file has -1.
constexpr int no_process_id = -1;
constexpr int no_descriptor = -1;

/// A worker as the training program sees it: the command it runs, its process, and the pipes the two talk through, one
/// line at a time. The timing worker runs the timing program itself; the profile worker runs it under Nsight Compute.
class TimingWorker {
 private:
  std::vector<std::string> command_;  // The program and its arguments, so a new worker can be started in its place.
  int reply_seconds_ = 0;  // How long an answer to one setting may take before the worker is taken as stuck.
  int process_id_ = no_process_id;  // The worker's process, the first of its own process group.
  int request_descriptor_ = no_descriptor;  // The pipe the training program writes requests into: the worker's input.
  int reply_descriptor_ = no_descriptor;  // The pipe the training program reads answers from: the worker's output.
  std::string reply_buffer_;  // What was read from the answer pipe past the last whole line, kept for the next read.

 public:
  const std::vector<std::string>& get_command() const { return command_; }
  void set_command(const std::vector<std::string>& command) { command_ = command; }
  int get_reply_seconds() const { return reply_seconds_; }
  void set_reply_seconds(int reply_seconds) { reply_seconds_ = reply_seconds; }
  int get_process_id() const { return process_id_; }
  void set_process_id(int process_id) { process_id_ = process_id; }
  int get_request_descriptor() const { return request_descriptor_; }
  void set_request_descriptor(int request_descriptor) { request_descriptor_ = request_descriptor; }
  int get_reply_descriptor() const { return reply_descriptor_; }
  void set_reply_descriptor(int reply_descriptor) { reply_descriptor_ = reply_descriptor; }
  const std::string& get_reply_buffer() const { return reply_buffer_; }
  void set_reply_buffer(const std::string& reply_buffer) { reply_buffer_ = reply_buffer; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_RUN_TIMING_WORKER_H
