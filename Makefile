CXX      = g++
NVCC     = nvcc
ARCH     ?= sm_80
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra
NVFLAGS  = -O2 -std=c++17 -arch=$(ARCH) -allow-unsupported-compiler

all: gen_graph cpu_test group_project

gen_graph: src/gen_graph.cpp src/graph.h
	$(CXX) $(CXXFLAGS) src/gen_graph.cpp -o gen_graph

cpu_test: src/cpu_test.cpp src/cpu_algo.h src/graph.h
	$(CXX) $(CXXFLAGS) src/cpu_test.cpp -o cpu_test

group_project: src/main.cu src/triangle.cuh src/components.cuh src/cpu_algo.h src/graph.h src/cuda_util.cuh
	$(NVCC) $(NVFLAGS) src/main.cu -o group_project

data: gen_graph
	mkdir -p data results logs
	./gen_graph data

test: data cpu_test group_project
	./cpu_test data
	./group_project test

bench: data group_project
	./group_project bench --data data --out results/benchmark.csv

clean:
	rm -f gen_graph cpu_test group_project

