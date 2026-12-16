// timing_worker.h: how the training program and its workers work together. The training program starts the kernel's
// timing program, build/<kernel>/<kernel>, as a process of its own, on its own or under Nsight Compute, and the two
// talk through two pipes, one line at a time: the training program sends a request, the run counts and a setting's
// values, and the worker answers with how the setting's run ended, its milliseconds and its TFLOP/s, and the GPU's
// state after it. A setting that crashes the GPU breaks the CUDA context of the process that ran it, so only the worker
// is lost: the training program sees it stop answering, counts the setting as crashed and starts a new worker.
//
// The processes and pipes are POSIX's, as Linux has them, where the tuner runs.
#ifndef TUNER_TIMING_WORKER_H
#define TUNER_TIMING_WORKER_H

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "config.h"
#include "structures/Enums.h"
#include "structures/Error.h"
#include "structures/run/KernelRunResult.h"
#include "structures/run/KernelSetting.h"
#include "structures/run/TimingRequest.h"
#include "structures/run/TimingWorker.h"

// The process's environment, which a new worker starts with.
extern char** environ;

namespace tuner {

// The system calls that start a worker, named in their errors.
constexpr const char* pipe_call_name = "pipe2";
constexpr const char* spawn_call_name = "posix_spawnp";
// How many bytes one read of the answer pipe takes at most.
constexpr std::size_t reply_read_bytes = 4096;
// The digits a number in an answer keeps, enough for a double's milliseconds to come back as they went.
constexpr int reply_number_digits = 17;

std::string make_timing_program_path(const std::string& kernel_name, const std::string& build_folder = default_build_folder);
TimingWorker start_timing_worker(const std::vector<std::string>& command, int reply_seconds);
KernelRunResult request_timing(TimingWorker& timing_worker, const TimingRequest& timing_request);
void stop_timing_worker(TimingWorker& timing_worker);
int kill_timing_worker(TimingWorker& timing_worker);
void close_timing_worker_pipes(TimingWorker& timing_worker);
bool write_line(int descriptor, const std::string& line);
std::optional<std::string> read_reply_line(TimingWorker& timing_worker, int timeout_seconds);
std::string make_timing_request_line(const TimingRequest& timing_request);
TimingRequest read_timing_request(const std::string& line);
std::string make_timing_reply_line(const KernelRunResult& kernel_run_result);
KernelRunResult read_timing_reply(const std::string& line);
void read_gpu_state(KernelRunResult& kernel_run_result, std::istringstream& line_stream);
std::string make_status_text(RunStatus status);
RunStatus read_status_text(const std::string& status_text);

/// Returns the path of a kernel's timing program, which make build links: the kernel's name, in the kernel's folder.
///
///   kernel_name    the kernel's name in kernels_build_config.json
///   build_folder   where the build puts each kernel's folder; default_build_folder when not given
inline std::string make_timing_program_path(const std::string& kernel_name, const std::string& build_folder) {
  return build_folder + "/" + kernel_name + "/" + kernel_name;
}

/// Starts a worker, a command that runs the timing program as a process of its own with a pipe from this program as
/// its standard input and a pipe to it as its standard output, and returns it once the timing program has made its
/// inputs and said it is ready.
///
///   command         the program and its arguments: the timing program, as make_timing_program_path gives it, or a
///                   profiler with the timing program among its arguments
///   reply_seconds   how long an answer to one setting may take before the worker is taken as stuck
inline TimingWorker start_timing_worker(const std::vector<std::string>& command, int reply_seconds) {
  const std::string& program_path = command[0];
  // A worker that crashed leaves the request pipe with no reader, and writing into it would end this program: with
  // the signal ignored, the write fails instead, and the setting is counted as crashed.
  std::signal(SIGPIPE, SIG_IGN);

  // Each pipe's [0] end is read and its [1] end written. O_CLOEXEC keeps all four ends out of the worker, which gets
  // only the two it is handed as its standard input and output.
  int request_pipe[2];
  int reply_pipe[2];
  const int request_pipe_result = pipe2(request_pipe, O_CLOEXEC);
  if (request_pipe_result != 0) throw Error(error_message::command_failed, pipe_call_name, program_path);
  const int reply_pipe_result = pipe2(reply_pipe, O_CLOEXEC);
  if (reply_pipe_result != 0) throw Error(error_message::command_failed, pipe_call_name, program_path);

  posix_spawn_file_actions_t file_actions;
  posix_spawn_file_actions_init(&file_actions);
  posix_spawn_file_actions_adddup2(&file_actions, request_pipe[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&file_actions, reply_pipe[1], STDOUT_FILENO);
  // The worker starts a process group of its own, so a worker that runs the timing program as its child, as a profiler
  // does, is stopped together with that child.
  posix_spawnattr_t spawn_attributes;
  posix_spawnattr_init(&spawn_attributes);
  posix_spawnattr_setflags(&spawn_attributes, POSIX_SPAWN_SETPGROUP);
  posix_spawnattr_setpgroup(&spawn_attributes, 0);
  // Each argument as a writable string, the program first; the list ends with a null pointer. posix_spawnp finds the
  // program on the PATH when its name has no folder, as a profiler's has.
  std::vector<std::vector<char>> argument_chars;
  for (const std::string& argument : command) {
    std::vector<char> chars(argument.begin(), argument.end());
    chars.push_back('\0');
    argument_chars.push_back(chars);
  }
  std::vector<char*> arguments;
  for (std::vector<char>& chars : argument_chars) {
    char* argument_text = chars.data();
    arguments.push_back(argument_text);
  }
  arguments.push_back(nullptr);
  char* program_text = arguments[0];
  char** argument_texts = arguments.data();
  pid_t process_id = 0;
  const int spawn_result = posix_spawnp(&process_id, program_text, &file_actions, &spawn_attributes, argument_texts, environ);
  posix_spawn_file_actions_destroy(&file_actions);
  posix_spawnattr_destroy(&spawn_attributes);
  // The worker has its own copies of its two ends now.
  close(request_pipe[0]);
  close(reply_pipe[1]);
  if (spawn_result != 0) {
    close(request_pipe[1]);
    close(reply_pipe[0]);
    throw Error(error_message::command_failed, spawn_call_name, program_path);
  }

  TimingWorker timing_worker;
  timing_worker.set_command(command);
  timing_worker.set_reply_seconds(reply_seconds);
  timing_worker.set_process_id(process_id);
  timing_worker.set_request_descriptor(request_pipe[1]);
  timing_worker.set_reply_descriptor(reply_pipe[0]);
  // The worker makes the kernel's inputs at the largest shape before it takes a setting, so it gets longer than a
  // setting does.
  const std::optional<std::string> ready_line = read_reply_line(timing_worker, worker_start_seconds);
  const bool is_ready = ready_line.has_value() && ready_line.value() == worker_ready_text;
  if (!is_ready) {
    kill_timing_worker(timing_worker);
    throw Error(error_message::command_failed, program_path);
  }
  return timing_worker;
}

/// Asks the worker to time one setting and returns how its run ended, with its milliseconds, TFLOP/s and the GPU's
/// state when it ran. A worker that crashes, or gives no answer within its reply_seconds, gives crashed and is ended: a
/// new one must be started before the next setting.
///
///   timing_worker    the worker, as start_timing_worker starts it; ended when the setting crashes
///   timing_request   the setting and how many runs to give it
inline KernelRunResult request_timing(TimingWorker& timing_worker, const TimingRequest& timing_request) {
  const std::string request_line = make_timing_request_line(timing_request);
  const int request_descriptor = timing_worker.get_request_descriptor();
  const bool is_sent = write_line(request_descriptor, request_line);
  const int reply_seconds = timing_worker.get_reply_seconds();
  std::optional<std::string> reply_line;
  if (is_sent) reply_line = read_reply_line(timing_worker, reply_seconds);

  // No answer: the worker died while it ran the setting, or hung on it.
  const bool is_answered = reply_line.has_value();
  if (!is_answered) {
    const std::vector<std::string>& command = timing_worker.get_command();
    const std::string program_path = command[0];
    const int wait_status = kill_timing_worker(timing_worker);
    // A worker that met an error of the tuner's own would meet it again on every setting, so the tuning stops.
    const bool is_tuner_error = WIFEXITED(wait_status) && WEXITSTATUS(wait_status) == worker_error_exit_code;
    if (is_tuner_error) throw Error(error_message::command_failed, program_path);
    KernelRunResult crashed_result;
    crashed_result.set_status(RunStatus::crashed);
    return crashed_result;
  }

  const std::string& reply_text = reply_line.value();
  const KernelRunResult kernel_run_result = read_timing_reply(reply_text);
  // A worker whose CUDA context broke answers crashed and exits.
  const RunStatus status = kernel_run_result.get_status();
  if (status == RunStatus::crashed) kill_timing_worker(timing_worker);
  return kernel_run_result;
}

/// Ends a worker that still answers: closes its request pipe, which it reads as the end of its work, and waits for it
/// to exit.
///
///   timing_worker   the worker, as start_timing_worker starts it; it is gone after
inline void stop_timing_worker(TimingWorker& timing_worker) {
  const int process_id = timing_worker.get_process_id();
  if (process_id == no_process_id) return;
  const int request_descriptor = timing_worker.get_request_descriptor();
  close(request_descriptor);
  timing_worker.set_request_descriptor(no_descriptor);
  waitpid(process_id, nullptr, 0);
  close_timing_worker_pipes(timing_worker);
  timing_worker.set_process_id(no_process_id);
}

/// Ends a worker at once, whatever it is doing, with every process of its group, waits for it to exit, and returns how
/// it ended, as waitpid gives it. A worker that has already exited keeps the way it ended.
///
///   timing_worker   the worker, as start_timing_worker starts it; it is gone after
inline int kill_timing_worker(TimingWorker& timing_worker) {
  const int process_id = timing_worker.get_process_id();
  int wait_status = 0;
  if (process_id == no_process_id) return wait_status;
  // A negative process id names the whole process group, which the worker started.
  kill(-process_id, SIGKILL);
  waitpid(process_id, &wait_status, 0);
  close_timing_worker_pipes(timing_worker);
  timing_worker.set_process_id(no_process_id);
  return wait_status;
}

/// Closes this program's ends of a worker's pipes, those still open, and forgets what was read past the last line.
///
///   timing_worker   the worker; its pipes are closed after
inline void close_timing_worker_pipes(TimingWorker& timing_worker) {
  const int request_descriptor = timing_worker.get_request_descriptor();
  const int reply_descriptor = timing_worker.get_reply_descriptor();
  if (request_descriptor != no_descriptor) close(request_descriptor);
  if (reply_descriptor != no_descriptor) close(reply_descriptor);
  timing_worker.set_request_descriptor(no_descriptor);
  timing_worker.set_reply_descriptor(no_descriptor);
  timing_worker.set_reply_buffer("");
}

/// Writes one line into a pipe, its end added, and returns whether all of it went in: a pipe whose reader is gone
/// takes nothing.
///
///   descriptor   the pipe's end to write into
///   line         the line, without its end
inline bool write_line(int descriptor, const std::string& line) {
  const std::string whole_line = line + "\n";
  const char* line_bytes = whole_line.data();
  const std::size_t line_size = whole_line.size();
  std::size_t written_count = 0;
  // A pipe can take a line in more than one write, so the rest is written until none is left.
  while (written_count < line_size) {
    const char* rest_bytes = line_bytes + written_count;
    const std::size_t rest_size = line_size - written_count;
    const ssize_t write_result = write(descriptor, rest_bytes, rest_size);
    // A signal can stop a write before it writes anything; it is only tried again.
    const bool is_interrupted = write_result < 0 && errno == EINTR;
    if (is_interrupted) continue;
    if (write_result <= 0) return false;
    written_count += static_cast<std::size_t>(write_result);
  }
  return true;
}

/// Returns the worker's next line, without its end, or nothing when none comes within the time limit or the worker is
/// gone.
///
///   timing_worker     the worker; what is read past the line is kept in its reply buffer for the next read
///   timeout_seconds   how long to wait for the whole line
inline std::optional<std::string> read_reply_line(TimingWorker& timing_worker, int timeout_seconds) {
  const int reply_descriptor = timing_worker.get_reply_descriptor();
  std::string reply_buffer = timing_worker.get_reply_buffer();
  // The time limit counts from the start of the wait, not from each read.
  const std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now();
  const std::chrono::seconds timeout_duration(timeout_seconds);
  const std::chrono::steady_clock::time_point deadline_time = start_time + timeout_duration;
  std::size_t line_end = reply_buffer.find('\n');
  while (line_end == std::string::npos) {
    const std::chrono::steady_clock::time_point now_time = std::chrono::steady_clock::now();
    if (now_time >= deadline_time) return std::nullopt;
    const std::chrono::steady_clock::duration left_time = deadline_time - now_time;
    const std::chrono::milliseconds left_duration = std::chrono::duration_cast<std::chrono::milliseconds>(left_time);
    const int milliseconds_left = static_cast<int>(left_duration.count());
    pollfd reply_poll;
    reply_poll.fd = reply_descriptor;
    reply_poll.events = POLLIN;
    reply_poll.revents = 0;
    const int poll_result = poll(&reply_poll, 1, milliseconds_left);
    const bool is_poll_interrupted = poll_result < 0 && errno == EINTR;
    if (is_poll_interrupted) continue;
    // 0: the time ran out; below 0: the pipe cannot be waited on.
    if (poll_result <= 0) return std::nullopt;
    char read_bytes[reply_read_bytes];
    const ssize_t read_count = read(reply_descriptor, read_bytes, reply_read_bytes);
    const bool is_read_interrupted = read_count < 0 && errno == EINTR;
    if (is_read_interrupted) continue;
    // 0 bytes: the worker's end is closed, so the worker has exited.
    if (read_count <= 0) return std::nullopt;
    const std::size_t read_size = static_cast<std::size_t>(read_count);
    reply_buffer.append(read_bytes, read_size);
    line_end = reply_buffer.find('\n');
  }
  const std::string line = reply_buffer.substr(0, line_end);
  const std::string rest = reply_buffer.substr(line_end + 1);
  timing_worker.set_reply_buffer(rest);
  return line;
}

/// Returns a request as one line: the warmup runs, the timed runs, then the setting's values apart by commas, as a
/// settings file writes them.
///
///   timing_request   the setting and how many runs to give it
inline std::string make_timing_request_line(const TimingRequest& timing_request) {
  const int warmup_run_count = timing_request.get_warmup_run_count();
  const int timed_run_count = timing_request.get_timed_run_count();
  const KernelSetting& kernel_setting = timing_request.get_kernel_setting();
  const std::vector<int>& knob_values = kernel_setting.get_knob_values();
  std::ostringstream request_line;
  request_line << warmup_run_count << ' ' << timed_run_count << ' ';
  for (std::size_t knob_index = 0; knob_index < knob_values.size(); ++knob_index) {
    const char* separator = knob_index == 0 ? "" : ",";
    const int knob_value = knob_values[knob_index];
    request_line << separator << knob_value;
  }
  return request_line.str();
}

/// Returns the request one line holds, as make_timing_request_line writes it.
///
///   line   the line, without its end
inline TimingRequest read_timing_request(const std::string& line) {
  std::istringstream line_stream(line);
  int warmup_run_count = 0;
  int timed_run_count = 0;
  std::string values_text;
  line_stream >> warmup_run_count >> timed_run_count >> values_text;
  const KernelSetting kernel_setting = KernelSetting::read_kernel_setting(values_text);
  TimingRequest timing_request;
  timing_request.set_warmup_run_count(warmup_run_count);
  timing_request.set_timed_run_count(timed_run_count);
  timing_request.set_kernel_setting(kernel_setting);
  return timing_request;
}

/// Returns an answer as one line: how the run ended, in dictionary.json's word, its milliseconds and its TFLOP/s, then
/// the GPU's SM clock, memory clock, power, power cap, temperature and throttle reason, or missing_number_text when the
/// GPU's state was not read.
///
///   kernel_run_result   how the setting's run ended
inline std::string make_timing_reply_line(const KernelRunResult& kernel_run_result) {
  const RunStatus status = kernel_run_result.get_status();
  const std::string status_text = make_status_text(status);
  const double milliseconds = kernel_run_result.get_milliseconds();
  const double tflops = kernel_run_result.get_tflops();
  std::ostringstream reply_line;
  reply_line << std::setprecision(reply_number_digits) << status_text << ' ' << milliseconds << ' ' << tflops;
  const bool has_gpu_state = kernel_run_result.has_gpu_state();
  if (!has_gpu_state) {
    reply_line << ' ' << missing_number_text;
    return reply_line.str();
  }
  const double sm_clock_mhz = kernel_run_result.get_sm_clock_mhz();
  const double memory_clock_mhz = kernel_run_result.get_memory_clock_mhz();
  const double power_watts = kernel_run_result.get_power_watts();
  const double power_cap_watts = kernel_run_result.get_power_cap_watts();
  const double temperature_celsius = kernel_run_result.get_temperature_celsius();
  const std::string& throttle_reason = kernel_run_result.get_throttle_reason();
  reply_line << ' ' << sm_clock_mhz << ' ' << memory_clock_mhz << ' ' << power_watts << ' ' << power_cap_watts << ' ' << temperature_celsius << ' ' << throttle_reason;
  return reply_line.str();
}

/// Returns the answer one line holds, as make_timing_reply_line writes it.
///
///   line   the line, without its end
inline KernelRunResult read_timing_reply(const std::string& line) {
  std::istringstream line_stream(line);
  std::string status_text;
  double milliseconds = 0.0;
  double tflops = 0.0;
  line_stream >> status_text >> milliseconds >> tflops;
  const RunStatus status = read_status_text(status_text);
  KernelRunResult kernel_run_result;
  kernel_run_result.set_status(status);
  kernel_run_result.set_milliseconds(milliseconds);
  kernel_run_result.set_tflops(tflops);
  read_gpu_state(kernel_run_result, line_stream);
  return kernel_run_result;
}

/// Reads the GPU's state from the rest of an answer line, as make_timing_reply_line writes it, into the run's result.
/// An answer without it, missing_number_text in its place, leaves the result without a GPU state.
///
///   kernel_run_result   the run's result; its GPU state is written
///   line_stream         the answer line, read up to the TFLOP/s
inline void read_gpu_state(KernelRunResult& kernel_run_result, std::istringstream& line_stream) {
  std::string sm_clock_text;
  line_stream >> sm_clock_text;
  const bool has_gpu_state = !sm_clock_text.empty() && sm_clock_text != missing_number_text;
  if (!has_gpu_state) return;
  const double sm_clock_mhz = std::stod(sm_clock_text);
  double memory_clock_mhz = 0.0;
  double power_watts = 0.0;
  double power_cap_watts = 0.0;
  double temperature_celsius = 0.0;
  std::string throttle_reason;
  line_stream >> memory_clock_mhz >> power_watts >> power_cap_watts >> temperature_celsius >> throttle_reason;
  kernel_run_result.set_has_gpu_state(true);
  kernel_run_result.set_sm_clock_mhz(sm_clock_mhz);
  kernel_run_result.set_memory_clock_mhz(memory_clock_mhz);
  kernel_run_result.set_power_watts(power_watts);
  kernel_run_result.set_power_cap_watts(power_cap_watts);
  kernel_run_result.set_temperature_celsius(temperature_celsius);
  kernel_run_result.set_throttle_reason(throttle_reason);
}

/// Returns the word dictionary.json's status uses for how a run ended.
///
///   status   how the run ended; never not_run, which a worker never answers
inline std::string make_status_text(RunStatus status) {
  if (status == RunStatus::ran) return ran_text;
  if (status == RunStatus::compile_failed) return compile_failed_text;
  if (status == RunStatus::launch_failed) return launch_failed_text;
  if (status == RunStatus::too_slow) return too_slow_text;
  if (status == RunStatus::crashed) return crashed_text;
  const int status_number = static_cast<int>(status);
  throw Error(error_message::unknown_value, status_number);
}

/// Returns how a run ended from dictionary.json's word for it.
///
///   status_text   the word, as make_status_text gives it
inline RunStatus read_status_text(const std::string& status_text) {
  if (status_text == ran_text) return RunStatus::ran;
  if (status_text == compile_failed_text) return RunStatus::compile_failed;
  if (status_text == launch_failed_text) return RunStatus::launch_failed;
  if (status_text == too_slow_text) return RunStatus::too_slow;
  if (status_text == crashed_text) return RunStatus::crashed;
  throw Error(error_message::unknown_value, status_text);
}

}  // namespace tuner

#endif  // TUNER_TIMING_WORKER_H
