"""compare_with_nanochat.py: times the setting a trained model writes for one shape against the setting nanochat's main
branch runs the kernel with, at the same shape, on this machine's GPU, and prints how many times faster the model's
setting runs.

    python python/compare_with_nanochat.py --model models/attention_output_8bit_baseline --shape 16384 1536 1536

It runs from the repository's root, on the machine that ran make build: the model writes its setting as cost_model.py
does, on the CPU, and the settings are timed by the kernel's timing program, build/<kernel>/<kernel>, run as a worker
as the training runs it. The worker reads one request a line, the warmup runs, the timed runs and the setting's values
in the order of the data set's first line, and answers each with how its runs ended, their milliseconds and their
TFLOP/s. nanochat's setting is the one the kernel's own file runs at: each knob's #define in the file
kernels_build_config.json names, its name the kernel's without _baseline, in capitals, then the knob's.

The two settings take turns, round after round, so a change in the GPU's clock over the run falls on both alike; each
round gives a setting as many runs as the training's validation does. A setting's time is the median over its rounds.
"""
import argparse
import json
import os
import select
import statistics
import subprocess
import time
from dataclasses import dataclass, field

from cost_model import CostModel

KERNELS_BUILD_CONFIG_PATH = "configs/kernels_build_config.json"
DATA_SET_CONFIG_PATH = "configs/data_set_config.json"
DATA_SET_FOLDER = "data"
DATA_SET_EXTENSION = ".csv"
BUILD_FOLDER = "build"
FILE_KEY = "file"                   # kernels_build_config.json: the kernel's file
KNOBS_KEY = "knobs"                 # data_set_config.json: the kernel's knobs
VALUES_KEY = "values"               # data_set_config.json: a knob's values
KERNEL_KEY = "kernel"               # config.json: the model's kernel
STEP_KEY = "step"                   # config.json: the step the model was saved after
PEAK_FP8_TFLOPS_KEY = "peak_fp8_tflops"   # config.json: the GPU's FP8 peak the model trained against
SIZE_NAMES = ("m", "n", "k")
BASELINE_SUFFIX = "_baseline"       # a kernel copied from nanochat's main branch ends in it; its macros do not
DEFINE_WORD = "#define"
MACRO_SEPARATOR = "_"
WORKER_READY_TEXT = "ready"         # config.h's worker_ready_text: the worker has made its inputs
CRASHED_TEXT = "crashed"            # config.h's crashed_text
RAN_TEXT = "ran"                    # config.h's ran_text
WORKER_ERROR_EXIT_CODE = 2          # config.h's worker_error_exit_code: the worker met an error of the tuner's own
WORKER_START_SECONDS = 120          # config.h's worker_start_seconds: the worker makes its inputs before it is ready
WORKER_REPLY_SECONDS = 10           # config.h's worker_reply_seconds: an answer that takes longer means a hung run
REPLY_READ_BYTES = 4096             # how many bytes one read of the worker's answers takes at most
WARMUP_RUN_COUNT = 3                # config.h's validation_warmup_run_count
TIMED_RUN_COUNT = 10                # config.h's validation_timed_run_count
ROUND_COUNT = 5                     # how many times each setting is timed
MODEL_NAME = "model"
NANOCHAT_NAME = "nanochat"


@dataclass
class TimingWorker:
    """The kernel's timing program, running as a process of its own, and what was read from it past its last line."""
    process: subprocess.Popen
    reply_buffer: bytes = b""


@dataclass
class RunReply:
    """How one request's runs ended, as the worker answers it: its status word, milliseconds and TFLOP/s."""
    status: str
    milliseconds: float
    tflops: float


@dataclass
class TimedSetting:
    """A setting, whose it is, and the worker's answer for each of its rounds."""
    name: str
    setting: dict
    run_replies: list = field(default_factory=list)


@dataclass
class RunSummary:
    """A setting's rounds in a few numbers: those that ran, and the status of each that did not."""
    ran_count: int
    median_milliseconds: float
    fastest_milliseconds: float
    slowest_milliseconds: float
    median_tflops: float
    failed_statuses: list


def main():
    """Prints the model's setting and nanochat's for one shape, each with its time, and how many times faster the
    model's runs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the model's folder, such as models/attention_output_8bit_baseline")
    parser.add_argument("--shape", required=True, type=int, nargs=3, metavar=("M", "N", "K"))
    arguments = parser.parse_args()

    cost_model = CostModel.load(arguments.model)
    kernel_name = cost_model.config[KERNEL_KEY]
    shape = arguments.shape
    check_shape_fits(kernel_name, shape)
    knob_names = read_knob_order(kernel_name)
    m, n, k = shape
    model_setting, _ = cost_model.fill_setting(m, n, k)
    nanochat_setting = read_nanochat_setting(kernel_name, knob_names, shape)
    model_timed_setting = TimedSetting(MODEL_NAME, model_setting)
    nanochat_timed_setting = TimedSetting(NANOCHAT_NAME, nanochat_setting)
    timed_settings = [model_timed_setting, nanochat_timed_setting]
    time_settings(kernel_name, knob_names, timed_settings)
    model_summary = summarize_runs(model_timed_setting.run_replies)
    nanochat_summary = summarize_runs(nanochat_timed_setting.run_replies)
    print_comparison(cost_model.config, shape, knob_names, model_timed_setting, model_summary, nanochat_timed_setting, nanochat_summary)


def check_shape_fits(kernel_name, shape):
    """Stops the program when a size is larger than the timing program's inputs, which it makes once, at each size
    knob's largest value in data_set_config.json.

        kernel_name   the kernel's name in the configs
        shape         m, n and k
    """
    with open(DATA_SET_CONFIG_PATH) as data_set_config_file:
        data_set_config = json.load(data_set_config_file)
    knobs_json = data_set_config[kernel_name][KNOBS_KEY]
    for size_name, size in zip(SIZE_NAMES, shape):
        listed_sizes = knobs_json[size_name][VALUES_KEY]
        largest_size = max(listed_sizes)
        if size > largest_size:
            raise ValueError(f"larger than the timing program's inputs: {size_name} {size}, at most {largest_size}")


def read_knob_order(kernel_name):
    """Returns the knobs' names in the order the worker takes a setting's values: the data set's first line.

        kernel_name   the kernel's name in the configs
    """
    settings_path = os.path.join(DATA_SET_FOLDER, kernel_name + DATA_SET_EXTENSION)
    with open(settings_path) as settings_file:
        names_line = settings_file.readline()
    stripped_line = names_line.strip()
    return stripped_line.split(",")


def read_nanochat_setting(kernel_name, knob_names, shape):
    """Returns the setting nanochat's main branch runs the kernel with, at this shape: each other knob's value is the
    #define the kernel's own file sets it to.

        kernel_name   the kernel's name in the configs
        knob_names    the knobs' names, as read_knob_order gives them
        shape         m, n and k
    """
    with open(KERNELS_BUILD_CONFIG_PATH) as kernels_build_config_file:
        kernels_build_config = json.load(kernels_build_config_file)
    kernel_file_path = kernels_build_config[kernel_name][FILE_KEY]
    macro_values = read_macro_values(kernel_file_path)
    # The kernel's macros carry main's name for it, which has no _baseline.
    main_kernel_name = kernel_name.removesuffix(BASELINE_SUFFIX)
    macro_prefix = main_kernel_name.upper() + MACRO_SEPARATOR
    setting = dict(zip(SIZE_NAMES, shape))
    for knob_name in knob_names:
        if knob_name in SIZE_NAMES:
            continue
        macro_name = macro_prefix + knob_name.upper()
        if macro_name not in macro_values:
            raise ValueError(f"not found: {macro_name}, {kernel_file_path}")
        setting[knob_name] = macro_values[macro_name]
    return setting


def read_macro_values(kernel_file_path):
    """Returns each macro a file defines as a whole number, by its name. A macro defined as anything else, an expression
    or a name, is left out.

        kernel_file_path   the kernel's file
    """
    macro_values = {}
    with open(kernel_file_path) as kernel_file:
        for line in kernel_file:
            words = line.split()
            is_define = len(words) >= 3 and words[0] == DEFINE_WORD
            if not is_define:
                continue
            macro_name = words[1]
            value_text = words[2]
            try:
                macro_values[macro_name] = int(value_text)
            except ValueError:
                continue
    return macro_values


def time_settings(kernel_name, knob_names, timed_settings):
    """Times each setting ROUND_COUNT times through the kernel's timing program, the settings taking turns, and adds
    each answer to its setting. A setting that crashes the GPU takes its worker with it, so a new one is started.

        kernel_name      the kernel's name in the configs
        knob_names       the knobs' names, as read_knob_order gives them
        timed_settings   the settings; their answers are added
    """
    program_path = os.path.join(BUILD_FOLDER, kernel_name, kernel_name)
    timing_worker = start_worker(program_path)
    for _ in range(ROUND_COUNT):
        for timed_setting in timed_settings:
            if timing_worker is None:
                timing_worker = start_worker(program_path)
            run_reply = request_run(timing_worker, knob_names, timed_setting.setting)
            timed_setting.run_replies.append(run_reply)
            if run_reply.status == CRASHED_TEXT:
                kill_worker(timing_worker)
                timing_worker = None
    if timing_worker is not None:
        stop_worker(timing_worker)


def start_worker(program_path):
    """Starts the kernel's timing program as a worker, a pipe from this program its standard input and a pipe to it its
    standard output, and returns it once the program has made its inputs and said it is ready.

        program_path   the timing program, build/<kernel>/<kernel>
    """
    # Unbuffered: the answers are read straight from the pipe, with a time limit.
    process = subprocess.Popen([program_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    timing_worker = TimingWorker(process)
    ready_line = read_worker_line(timing_worker, WORKER_START_SECONDS)
    if ready_line != WORKER_READY_TEXT:
        kill_worker(timing_worker)
        raise RuntimeError(f"command failed: {program_path}")
    return timing_worker


def request_run(timing_worker, knob_names, setting):
    """Asks the worker to time one setting and returns how its runs ended. A worker that gives no answer in time, or
    exits, has crashed with the setting; one that exits with WORKER_ERROR_EXIT_CODE met an error of the tuner's own,
    which every setting would meet, so the program stops.

        timing_worker   the worker, as start_worker starts it
        knob_names      the knobs' names, as read_knob_order gives them
        setting         every knob's value, by its name
    """
    knob_values = [str(setting[knob_name]) for knob_name in knob_names]
    values_text = ",".join(knob_values)
    request_line = f"{WARMUP_RUN_COUNT} {TIMED_RUN_COUNT} {values_text}\n"
    request_bytes = request_line.encode()
    reply_line = None
    try:
        timing_worker.process.stdin.write(request_bytes)
        reply_line = read_worker_line(timing_worker, WORKER_REPLY_SECONDS)
    except BrokenPipeError:
        pass
    if reply_line is None:
        exit_code = kill_worker(timing_worker)
        if exit_code == WORKER_ERROR_EXIT_CODE:
            raise RuntimeError(f"command failed: {timing_worker.process.args[0]}")
        return RunReply(CRASHED_TEXT, 0.0, 0.0)
    reply_words = reply_line.split()
    status = reply_words[0]
    milliseconds = float(reply_words[1])
    tflops = float(reply_words[2])
    return RunReply(status, milliseconds, tflops)


def read_worker_line(timing_worker, timeout_seconds):
    """Returns the worker's next line, without its end, or None when none comes within the time limit or the worker is
    gone.

        timing_worker     the worker; what is read past the line is kept in its reply buffer for the next read
        timeout_seconds   how long to wait for the whole line
    """
    reply_descriptor = timing_worker.process.stdout.fileno()
    # The time limit counts from the start of the wait, not from each read.
    deadline_seconds = time.monotonic() + timeout_seconds
    while b"\n" not in timing_worker.reply_buffer:
        seconds_left = deadline_seconds - time.monotonic()
        if seconds_left <= 0:
            return None
        readable_descriptors, _, _ = select.select([reply_descriptor], [], [], seconds_left)
        if not readable_descriptors:
            return None
        read_bytes = os.read(reply_descriptor, REPLY_READ_BYTES)
        # No bytes: the worker's end is closed, so the worker has exited.
        if not read_bytes:
            return None
        timing_worker.reply_buffer += read_bytes
    line_bytes, _, rest_bytes = timing_worker.reply_buffer.partition(b"\n")
    timing_worker.reply_buffer = rest_bytes
    return line_bytes.decode()


def stop_worker(timing_worker):
    """Ends a worker that still answers: closes its standard input, which it reads as the end of its work, and waits
    for it to exit.

        timing_worker   the worker, as start_worker starts it
    """
    timing_worker.process.stdin.close()
    timing_worker.process.wait()


def kill_worker(timing_worker):
    """Ends a worker at once, whatever it is doing, waits for it to exit, and returns its exit code. A worker that has
    already exited keeps the way it ended.

        timing_worker   the worker, as start_worker starts it
    """
    is_running = timing_worker.process.poll() is None
    if is_running:
        timing_worker.process.kill()
    return timing_worker.process.wait()


def summarize_runs(run_replies):
    """Returns a setting's rounds in a few numbers: the median, fastest and slowest milliseconds and the median TFLOP/s
    of those that ran, and the status of each that did not.

        run_replies   the worker's answer for each round
    """
    ran_replies = [run_reply for run_reply in run_replies if run_reply.status == RAN_TEXT]
    failed_statuses = [run_reply.status for run_reply in run_replies if run_reply.status != RAN_TEXT]
    ran_count = len(ran_replies)
    if ran_count == 0:
        return RunSummary(0, 0.0, 0.0, 0.0, 0.0, failed_statuses)
    milliseconds = [run_reply.milliseconds for run_reply in ran_replies]
    tflops = [run_reply.tflops for run_reply in ran_replies]
    median_milliseconds = statistics.median(milliseconds)
    fastest_milliseconds = min(milliseconds)
    slowest_milliseconds = max(milliseconds)
    median_tflops = statistics.median(tflops)
    return RunSummary(ran_count, median_milliseconds, fastest_milliseconds, slowest_milliseconds, median_tflops, failed_statuses)


def print_comparison(model_config, shape, knob_names, model_timed_setting, model_summary, nanochat_timed_setting, nanochat_summary):
    """Prints the shape, each setting with its time, and how many times faster the model's setting runs than
    nanochat's.

        model_config             the model's config.json
        shape                    m, n and k
        knob_names               the knobs' names, as read_knob_order gives them
        model_timed_setting      the model's setting and its answers
        model_summary            the model's rounds, as summarize_runs gives them
        nanochat_timed_setting   nanochat's setting and its answers
        nanochat_summary         nanochat's rounds, as summarize_runs gives them
    """
    m, n, k = shape
    print(f"{model_config[KERNEL_KEY]} at m {m} n {n} k {k}, the model of step {model_config[STEP_KEY]}")
    print(f"each setting timed {ROUND_COUNT} times, {WARMUP_RUN_COUNT} warmup + {TIMED_RUN_COUNT} timed runs each, the two taking turns")
    peak_fp8_tflops = model_config[PEAK_FP8_TFLOPS_KEY]
    print_timed_setting(model_timed_setting, model_summary, knob_names, peak_fp8_tflops)
    print_timed_setting(nanochat_timed_setting, nanochat_summary, knob_names, peak_fp8_tflops)
    both_ran = model_summary.ran_count > 0 and nanochat_summary.ran_count > 0
    if not both_ran:
        print("no comparison: a setting never ran")
        return
    # Above 1: the model's setting is the faster.
    speedup = nanochat_summary.median_milliseconds / model_summary.median_milliseconds
    print(f"the model's setting runs {speedup:.2f} times as fast as nanochat's")


def print_timed_setting(timed_setting, run_summary, knob_names, peak_fp8_tflops):
    """Prints one setting on two lines: its knobs but the sizes, then its median time, the spread of its rounds, its
    TFLOP/s and how close to the FP8 peak it comes, or how its rounds failed.

        timed_setting     the setting and its answers
        run_summary       its rounds, as summarize_runs gives them
        knob_names        the knobs' names, as read_knob_order gives them
        peak_fp8_tflops   the GPU's FP8 peak, from the model's config.json
    """
    knob_texts = [f"{knob_name} {timed_setting.setting[knob_name]}" for knob_name in knob_names if knob_name not in SIZE_NAMES]
    knobs_text = " | ".join(knob_texts)
    print(f"{timed_setting.name:9s} {knobs_text}")
    if run_summary.failed_statuses:
        failed_text = ", ".join(run_summary.failed_statuses)
        print(f"{'':9s} {len(run_summary.failed_statuses)} of {ROUND_COUNT} rounds did not run: {failed_text}")
    if run_summary.ran_count == 0:
        return
    peak_percent = 100.0 * run_summary.median_tflops / peak_fp8_tflops
    print(f"{'':9s} {run_summary.median_milliseconds:.4f} ms, from {run_summary.fastest_milliseconds:.4f} to {run_summary.slowest_milliseconds:.4f} | {run_summary.median_tflops:.1f} TFLOP/s | {peak_percent:.1f}% of the FP8 peak")


if __name__ == "__main__":
    main()
