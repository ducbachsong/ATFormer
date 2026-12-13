// write_data_set.cpp: the program that writes the data set of the kernel built_kernel_name names in config.h, from
// data_set_config.json into data/, on the CPU. It runs from the repository's root, before the tuning
// program, which reads the file.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "../tuner/config.h"
#include "../tuner/data_set.h"
#include "../tuner/structures/Error.h"
#include "../tuner/structures/build/KernelBuildConfig.h"

int main() {
  using namespace tuner;
  try {
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::string settings_path = write_kernel_settings(kernel_build_config);
    const char* settings_text = settings_path.c_str();
    std::printf("data set: %s\n", settings_text);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
