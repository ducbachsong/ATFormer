# Makefile: builds and runs the tuner's programs, from the repository's root. The kernel is the one built_kernel_name
# names in tuner/config.h.
#
#   make data     write the kernel's data set, data/<kernel>.csv, a new pick each run: with build_mode data_set, build
#                 again after it
#   make build    build the kernel's copies, as build_mode in tuner/config.h says (all: one for every combination of
#                 the compiled knobs; data_set: one for each group of the data set's settings with the same compiled
#                 knobs), and link the kernel's tuning program, build/<kernel>/<kernel>
#   make relink   link the tuning program again, after a change to tools/train_cost_model.cu only
#   make train    time settings and train the cost model, saving models/<kernel>/
#   make test     check that every knob value has a token id in configs/dictionary.json
#   make clean    delete build/

CXX ?= g++
NVCC ?= nvcc
CXXFLAGS = -std=c++17 -O2
NVCCFLAGS = -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a

KERNEL := $(shell sed -n 's/.*built_kernel_name = "\(.*\)";.*/\1/p' tuner/config.h)
PROGRAM := build/$(KERNEL)/$(KERNEL)

.PHONY: data build relink train test clean

data: build/write_data_set
	./build/write_data_set

build: build/build_kernel
	./build/build_kernel

relink:
	$(NVCC) $(NVCCFLAGS) --options-file build/$(KERNEL)/kernel_flags.txt tools/train_cost_model.cu \
		--options-file build/$(KERNEL)/objects.txt -o $(PROGRAM)

train:
	./$(PROGRAM)

test: build/test_dictionary
	./build/test_dictionary

build/write_data_set: tools/write_data_set.cpp tuner/data_set.h tuner/config.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/build_kernel: tools/build_kernel.cpp tuner/config.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

build/test_dictionary: tests/test_dictionary.cpp tuner/config.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -rf build
