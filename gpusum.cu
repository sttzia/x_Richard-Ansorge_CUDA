// Programming in Parallel with CUDA - supporting code by Richard Ansorge 
// copyright 2021 is licensed under CC BY-NC 4.0 for non-commercial use
// This code may be freely changed but please retain an acknowledgement

// program 1.3 gpusum - Tiled version for handling large step counts
// 
// RTX 2070
// C:\Users\Richard\OneDrive\toGit2>bin\gpusum.exe 1000000000 1000
// gpu sum = 2.0000000134, steps 1000000000 terms 1000 time 1881.113 ms
// 
// RTX 3080
// C:\Users\Richard\OneDrive\toGit2>bin\gpusum.exe 1000000000 1000
// gpu sum = 1.9999998123, steps 1000000000 terms 1000 time 726.253 ms

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include "cxtimers.h"              // cx timers

__host__ __device__ inline float sinsum(float x,int terms)
{
	float x2 = x*x;
	float term = x;   // first term of series
	float sum = term; // sum of terms so far
	for(int n = 1; n < terms; n++){
		term *= -x2 / (2*n*(2*n+1));  // build factorial
		sum += term;
	}
	return sum;
}

// Original kernel (for small step counts)
__global__ void gpu_sin(float *sums,int steps,int terms,float step_size)
{
	int step = blockIdx.x*blockDim.x+threadIdx.x; // unique thread ID
	if(step<steps){
		float x = step_size*step;
		sums[step] = sinsum(x,terms);  // store sin values in array
	}
}

// Tiled kernel: processes a tile of steps with global step offset
__global__ void gpu_sin_tiled(float *sums, int tile_size, int global_steps, int step_offset, int terms, float step_size)
{
	int local_idx = blockIdx.x*blockDim.x+threadIdx.x; // index within tile
	if(local_idx >= tile_size) return;
	
	int step = step_offset + local_idx;  // global step index
	if(step >= global_steps) return;
	
	float x = step_size * step;
	sums[local_idx] = sinsum(x, terms);
}

int main(int argc,char *argv[])
{
	int steps = (argc > 1) ? atoi(argv[1]) : 10000000; // get command
	int terms = (argc > 2) ? atoi(argv[2]) : 1000;     // line arguments
	int threads = 256;

	double pi = 3.14159265358979323;
	double step_size = pi / (steps-1); // NB n-1 steps between n points

	// Use tiling if steps > 100M, otherwise use single-shot kernel
	cx::timer tim;
	double gpu_sum = 0.0;

	const int tile_size = 50000000;  // 50M floats = 200 MB per tile
	bool use_tiling = (steps > tile_size);

	if (!use_tiling) {
		// Single-shot for small step counts
		int blocks = (steps + threads - 1) / threads;
		thrust::device_vector<float> dsums(steps);
		float *dptr = thrust::raw_pointer_cast(&dsums[0]);

		gpu_sin<<<blocks, threads>>>(dptr, steps, terms, (float)step_size);
		
		cudaError_t err = cudaGetLastError();
		if (err != cudaSuccess) {
			printf("Kernel launch failed: %s\n", cudaGetErrorString(err));
			return 1;
		}
		err = cudaDeviceSynchronize();
		if (err != cudaSuccess) {
			printf("Kernel execution failed: %s\n", cudaGetErrorString(err));
			return 1;
		}
		
		gpu_sum = thrust::reduce(dsums.begin(), dsums.end());
	} else {
		// Tiled processing for large step counts
		thrust::device_vector<float> dsums(tile_size);
		float *dptr = thrust::raw_pointer_cast(&dsums[0]);

		for (int step_offset = 0; step_offset < steps; step_offset += tile_size) {
			int current_tile_size = (step_offset + tile_size < steps) ? tile_size : (steps - step_offset);
			int blocks = (current_tile_size + threads - 1) / threads;

			// Launch kernel for this tile
			gpu_sin_tiled<<<blocks, threads>>>(dptr, current_tile_size, steps, step_offset, terms, (float)step_size);
			
			cudaError_t err = cudaGetLastError();
			if (err != cudaSuccess) {
				printf("Kernel launch failed at tile starting %d: %s\n", step_offset, cudaGetErrorString(err));
				return 1;
			}
			err = cudaDeviceSynchronize();
			if (err != cudaSuccess) {
				printf("Kernel execution failed at tile starting %d: %s\n", step_offset, cudaGetErrorString(err));
				return 1;
			}

			// Reduce this tile and accumulate
			double tile_sum = thrust::reduce(dsums.begin(), dsums.begin() + current_tile_size);
			gpu_sum += tile_sum;
		}
	}

	double gpu_time = tim.lap_ms(); // get elapsed time
	double gpu_secs = gpu_time / 1000.0;

	// Trapezoidal Rule Correction
	gpu_sum -= 0.5*(sinsum(0.0f,terms)+sinsum(pi,terms));
	gpu_sum *= step_size;
	printf("gpu sum = %.10f, steps %d terms %d time %.3f ms (%.3f s)%s\n",
		gpu_sum, steps, terms, gpu_time, gpu_secs, use_tiling ? " [tiled]" : "");
	return 0;
}