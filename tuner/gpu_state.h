// gpu_state.h: reads the GPU's state through NVML, NVIDIA's management library, right after a run: its clocks, the
// power it draws and may draw, its temperature, and why it holds its clocks back. The timing program adds it to each
// run that ran, so the model learns how a setting's time moves with the GPU's state.
#ifndef TUNER_GPU_STATE_H
#define TUNER_GPU_STATE_H

#include <cuda_runtime.h>
#include <nvml.h>

#include "config.h"
#include "cuda_error.h"
#include "structures/Error.h"
#include "structures/run/KernelRunResult.h"

namespace tuner {

// The calls that can fail, named in their errors.
constexpr const char* nvml_init_name = "nvmlInit";
constexpr const char* cuda_pci_bus_id_name = "cudaDeviceGetPCIBusId";
constexpr const char* nvml_device_name = "nvmlDeviceGetHandleByPciBusId";
constexpr const char* nvml_clock_name = "nvmlDeviceGetClockInfo";
constexpr const char* nvml_power_name = "nvmlDeviceGetPowerUsage";
constexpr const char* nvml_power_cap_name = "nvmlDeviceGetEnforcedPowerLimit";
constexpr const char* nvml_temperature_name = "nvmlDeviceGetTemperature";
constexpr const char* nvml_throttle_name = "nvmlDeviceGetCurrentClocksEventReasons";
// NVML gives power in milliwatts.
constexpr double milliwatts_per_watt = 1000.0;

nvmlDevice_t open_nvml_device();
void add_gpu_state(KernelRunResult& kernel_run_result, nvmlDevice_t nvml_device);
const char* make_throttle_reason_text(unsigned long long throttle_reasons);
void check_nvml(nvmlReturn_t nvml_result, const char* call_name);

/// Starts NVML and returns its handle to the GPU the tuner runs on, found by the PCI bus id CUDA gives it: NVML and
/// CUDA may count the GPUs in different orders.
inline nvmlDevice_t open_nvml_device() {
  const nvmlReturn_t init_result = nvmlInit();
  check_nvml(init_result, nvml_init_name);
  char pci_bus_id[pci_bus_id_length];
  const cudaError_t pci_bus_id_result = cudaDeviceGetPCIBusId(pci_bus_id, pci_bus_id_length, cuda_device);
  check_cuda(pci_bus_id_result, cuda_pci_bus_id_name);
  nvmlDevice_t nvml_device;
  const nvmlReturn_t device_result = nvmlDeviceGetHandleByPciBusId(pci_bus_id, &nvml_device);
  check_nvml(device_result, nvml_device_name);
  return nvml_device;
}

/// Reads the GPU's state now and adds it to the run's result.
///
///   kernel_run_result   the run that just ended; its GPU state is written
///   nvml_device         the GPU, as open_nvml_device gives it
inline void add_gpu_state(KernelRunResult& kernel_run_result, nvmlDevice_t nvml_device) {
  unsigned int sm_clock_mhz = 0;
  unsigned int memory_clock_mhz = 0;
  unsigned int power_milliwatts = 0;
  unsigned int power_cap_milliwatts = 0;
  unsigned int temperature_celsius = 0;
  unsigned long long throttle_reasons = 0;
  const nvmlReturn_t sm_clock_result = nvmlDeviceGetClockInfo(nvml_device, NVML_CLOCK_SM, &sm_clock_mhz);
  check_nvml(sm_clock_result, nvml_clock_name);
  const nvmlReturn_t memory_clock_result = nvmlDeviceGetClockInfo(nvml_device, NVML_CLOCK_MEM, &memory_clock_mhz);
  check_nvml(memory_clock_result, nvml_clock_name);
  const nvmlReturn_t power_result = nvmlDeviceGetPowerUsage(nvml_device, &power_milliwatts);
  check_nvml(power_result, nvml_power_name);
  const nvmlReturn_t power_cap_result = nvmlDeviceGetEnforcedPowerLimit(nvml_device, &power_cap_milliwatts);
  check_nvml(power_cap_result, nvml_power_cap_name);
  const nvmlReturn_t temperature_result = nvmlDeviceGetTemperature(nvml_device, NVML_TEMPERATURE_GPU, &temperature_celsius);
  check_nvml(temperature_result, nvml_temperature_name);
  const nvmlReturn_t throttle_result = nvmlDeviceGetCurrentClocksEventReasons(nvml_device, &throttle_reasons);
  check_nvml(throttle_result, nvml_throttle_name);

  const double power_watts = static_cast<double>(power_milliwatts) / milliwatts_per_watt;
  const double power_cap_watts = static_cast<double>(power_cap_milliwatts) / milliwatts_per_watt;
  const char* throttle_reason_text = make_throttle_reason_text(throttle_reasons);
  kernel_run_result.set_has_gpu_state(true);
  kernel_run_result.set_sm_clock_mhz(sm_clock_mhz);
  kernel_run_result.set_memory_clock_mhz(memory_clock_mhz);
  kernel_run_result.set_power_watts(power_watts);
  kernel_run_result.set_power_cap_watts(power_cap_watts);
  kernel_run_result.set_temperature_celsius(temperature_celsius);
  kernel_run_result.set_throttle_reason(throttle_reason_text);
}

/// Returns dictionary.json's name for why the GPU holds its clocks back. NVML can give several reasons at once; the
/// worst is kept, the hardware's own brakes first, since it slows the run the most.
///
///   throttle_reasons   NVML's reasons, one bit each
inline const char* make_throttle_reason_text(unsigned long long throttle_reasons) {
  if (throttle_reasons & nvmlClocksThrottleReasonHwPowerBrakeSlowdown) return throttle_hardware_power_brake_text;
  if (throttle_reasons & nvmlClocksThrottleReasonHwThermalSlowdown) return throttle_hardware_thermal_text;
  if (throttle_reasons & nvmlClocksThrottleReasonHwSlowdown) return throttle_hardware_slowdown_text;
  if (throttle_reasons & nvmlClocksThrottleReasonSwThermalSlowdown) return throttle_software_thermal_text;
  if (throttle_reasons & nvmlClocksThrottleReasonSwPowerCap) return throttle_software_power_cap_text;
  if (throttle_reasons & nvmlClocksThrottleReasonSyncBoost) return throttle_sync_boost_text;
  if (throttle_reasons & nvmlClocksThrottleReasonApplicationsClocksSetting) return throttle_applications_clocks_text;
  if (throttle_reasons & nvmlClocksThrottleReasonGpuIdle) return throttle_idle_text;
  return throttle_none_text;
}

/// Throws when an NVML call failed, with NVML's own words for why.
///
///   nvml_result   what the call returned
///   call_name     the call, named in the error
inline void check_nvml(nvmlReturn_t nvml_result, const char* call_name) {
  if (nvml_result == NVML_SUCCESS) return;
  const char* error_text = nvmlErrorString(nvml_result);
  throw Error(error_message::nvml_failed, call_name, error_text);
}

}  // namespace tuner

#endif  // TUNER_GPU_STATE_H
