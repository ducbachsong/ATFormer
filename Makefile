# Makefile: builds and runs the tuner's programs, from the repository's root. The kernel is the one built_kernel_name
# names in tuner/config.h.
#
#   make data     write the kernel's data set, data/<kernel>.csv, a new pick each run: with build_mode data_set, build
#                 again after it
#   make build    build the kernel's copies, as build_mode in tuner/config.h says (all: one for every combination of
#                 the compiled knobs; data_set: one for each group of the data set's settings with the same compiled
#                 knobs), and link the kernel's timing program, build/<kernel>/<kernel>
#   make relink   link the timing program again, after a change to tools/time_kernel_settings.cu only
#   make train    build the training program, build/train_cost_model, if it changed, and run it: it pretrains the
#                 cost model to fill in hidden knobs on the data set's settings, timed through the timing program, run
#                 as a worker; then trains it with GRPO on settings it fills in itself, timed the same way; saving
#                 models/<kernel>/
#   make test     check configs/dictionary.json: every knob value has a token id, every knob, category and number has
#                 a hidden token, every token is used, no id gap
#   make chm      compile the help file, docs/ATFormer.chm, from its pages in docs/chm/
#   make clean    delete build/

CXX ?= g++
NVCC ?= nvcc
CXXFLAGS = -std=c++17 -O2
NVCCFLAGS = -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a
# The timing program reads the GPU's state through NVML: the link takes NVML's stub from the CUDA toolkit, as
# nvml_library_folder in tuner/config.h says for the builder's own link.
NVML_FLAGS = -L/usr/local/cuda/lib64/stubs -lnvidia-ml
# Free Pascal's CHM compiler (Ubuntu's fp-utils); Microsoft's hhc.exe compiles the same project.
CHMCMD ?= chmcmd

KERNEL := $(shell sed -n 's/.*built_kernel_name = "\(.*\)";.*/\1/p' tuner/config.h)
TIMING_PROGRAM := build/$(KERNEL)/$(KERNEL)
# Every header the training program can include, so a change to any of them builds it again.
TRAIN_HEADERS := $(wildcard common/*.h common/*.cuh kernels/*.cuh third_party/*.hpp tuner/*.h tuner/structures/*.h \
	tuner/structures/*/*.h tuner/structures/*/*.cuh)

.PHONY: data build relink train test chm clean

data: build/write_data_set
	./build/write_data_set

build: build/build_kernel
	./build/build_kernel

relink:
	$(NVCC) $(NVCCFLAGS) --options-file build/$(KERNEL)/kernel_flags.txt tools/time_kernel_settings.cu \
		--options-file build/$(KERNEL)/objects.txt $(NVML_FLAGS) -o $(TIMING_PROGRAM)

train: build/train_cost_model
	./build/train_cost_model

test: build/test_dictionary
	./build/test_dictionary

build/write_data_set: tools/write_data_set.cpp tuner/data_set.h tuner/config.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/build_kernel: tools/build_kernel.cpp tuner/config.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

build/train_cost_model: tools/train_cost_model.cu $(TRAIN_HEADERS)
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $< -o $@

build/test_dictionary: tests/test_dictionary.cpp tuner/config.h tuner/structures/cost_model/Tokenizer.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

chm:
	cd docs/chm && $(CHMCMD) ATFormer.hhp && mv ATFormer.chm ../ATFormer.chm

clean:
	rm -rf build
