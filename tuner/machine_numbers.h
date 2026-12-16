// machine_numbers.h: reads the numbers that describe the GPU the tuner runs on and stay the same all through a run:
// its SMs, its L2, its top SM clock, its FP8 peak and memory bandwidth, and the driver's and CUDA's versions. Each
// setting's row holds them, by dictionary.json's names, so a model trained on one GPU learns what holds there.
#ifndef TUNER_MACHINE_NUMBERS_H
#define TUNER_MACHINE_NUMBERS_H

#include <map>
#include <string>

#include <cuda_runtime.h>

#include "config.h"
#include "cuda_error.h"

namespace tuner {

// The CUDA calls that read them, named in their errors.
constexpr const char* cuda_attribute_name = "cudaDeviceGetAttribute";
constexpr const char* cuda_driver_version_name = "cudaDriverGetVersion";
constexpr const char* cuda_runtime_version_name = "cudaRuntimeGetVersion";
// CUDA gives clocks in kHz and the L2 in bytes.
constexpr double hertz_per_kilohertz = 1e3;
constexpr double kilohertz_per_megahertz = 1e3;
constexpr double bytes_per_megabyte = 1024.0 * 1024.0;
// High-bandwidth memory moves data on both edges of its clock: two transfers a clock.
constexpr double memory_transfers_per_clock = 2.0;
constexpr double bits_per_byte = 8.0;

std::map<std::string, double> read_machine_numbers();
int read_device_attribute(cudaDeviceAttr device_attribute);
double compute_peak_fp8_tflops(int sm_count, int clock_khz);
double compute_peak_bandwidth_gigabytes_per_second(int memory_clock_khz, int memory_bus_bits);

/// Returns the GPU's numbers, by their names in dictionary.json.
inline std::map<std::string, double> read_machine_numbers() {
  const int sm_count = read_device_attribute(cudaDevAttrMultiProcessorCount);
  const int l2_bytes = read_device_attribute(cudaDevAttrL2CacheSize);
  const int clock_khz = read_device_attribute(cudaDevAttrClockRate);
  const int memory_clock_khz = read_device_attribute(cudaDevAttrMemoryClockRate);
  const int memory_bus_bits = read_device_attribute(cudaDevAttrGlobalMemoryBusWidth);
  int driver_version = 0;
  const cudaError_t driver_result = cudaDriverGetVersion(&driver_version);
  check_cuda(driver_result, cuda_driver_version_name);
  int cuda_version = 0;
  const cudaError_t runtime_result = cudaRuntimeGetVersion(&cuda_version);
  check_cuda(runtime_result, cuda_runtime_version_name);

  const double peak_fp8_tflops = compute_peak_fp8_tflops(sm_count, clock_khz);
  const double peak_bandwidth_gigabytes_per_second = compute_peak_bandwidth_gigabytes_per_second(memory_clock_khz, memory_bus_bits);
  std::map<std::string, double> machine_numbers;
  machine_numbers[sm_count_key] = sm_count;
  machine_numbers[l2_megabytes_key] = static_cast<double>(l2_bytes) / bytes_per_megabyte;
  machine_numbers[peak_sm_clock_mhz_key] = static_cast<double>(clock_khz) / kilohertz_per_megahertz;
  machine_numbers[peak_fp8_tflops_key] = peak_fp8_tflops;
  machine_numbers[peak_bandwidth_gigabytes_per_second_key] = peak_bandwidth_gigabytes_per_second;
  machine_numbers[driver_version_key] = driver_version;
  machine_numbers[cuda_version_key] = cuda_version;
  return machine_numbers;
}

/// Returns one of the GPU's attributes, as CUDA gives it.
///
///   device_attribute   the attribute
inline int read_device_attribute(cudaDeviceAttr device_attribute) {
  int attribute_value = 0;
  const cudaError_t attribute_result = cudaDeviceGetAttribute(&attribute_value, device_attribute, cuda_device);
  check_cuda(attribute_result, cuda_attribute_name);
  return attribute_value;
}

/// Returns the tensor cores' FP8 peak at the GPU's top SM clock, in TFLOP/s: the SMs x fp8_operations_per_sm_per_clock
/// x the top clock.
///
///   sm_count    the GPU's SMs
///   clock_khz   its top SM clock
inline double compute_peak_fp8_tflops(int sm_count, int clock_khz) {
  const double clocks_per_second = static_cast<double>(clock_khz) * hertz_per_kilohertz;
  const double operations_per_second = static_cast<double>(sm_count) * fp8_operations_per_sm_per_clock * clocks_per_second;
  return operations_per_second / operations_per_teraoperation;
}

/// Returns the memory's peak bandwidth, in GB/s: its transfers a second x the bytes its bus moves in one.
///
///   memory_clock_khz   the memory's top clock
///   memory_bus_bits    its bus's width
inline double compute_peak_bandwidth_gigabytes_per_second(int memory_clock_khz, int memory_bus_bits) {
  const double transfers_per_second = memory_transfers_per_clock * static_cast<double>(memory_clock_khz) * hertz_per_kilohertz;
  const double bytes_per_transfer = static_cast<double>(memory_bus_bits) / bits_per_byte;
  return transfers_per_second * bytes_per_transfer / bytes_per_gigabyte;
}

}  // namespace tuner

#endif  // TUNER_MACHINE_NUMBERS_H
