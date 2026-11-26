
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <string>
#include <cuda_runtime.h>
#include <cufft.h>

using namespace std;
using namespace chrono;

// Check CUDA errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA Error: " << cudaGetErrorString(err) \
                 << endl; \
            return 1; \
        } \
    } while (0)

// Check cuFFT errors
#define CUFFT_CHECK(call) \
    do { \
        cufftResult err = call; \
        if (err != CUFFT_SUCCESS) { \
            cerr << "cuFFT Error: " << err << endl; \
            return 1; \
        } \
    } while (0)

// CUDA kernel for frequency filtering
__global__ void frequencyFilter(
    cufftComplex* freq,
    int samples,
    int numSignals,
    float fs,
    float cutoff)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int totalBins = numSignals * (samples / 2 + 1);

    if (idx < totalBins)
    {
        int bin = idx % (samples / 2 + 1);

        float frequency = (float)bin * fs / samples;

        if (frequency > cutoff)
        {
            freq[idx].x = 0.0f;
            freq[idx].y = 0.0f;
        }
    }
}

// CUDA kernel for inverse FFT normalization
__global__ void normalizeOutput(
    float* output,
    int totalSamples,
    int samples)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < totalSamples)
    {
        output[idx] /= samples;
    }
}

int main(int argc, char* argv[])
{
    const string inputPath = argc > 1 ? argv[1] : "signals.bin";
    const string outputPath = argc > 2 ? argv[2] : "gpu_filtered.bin";
    if (argc > 3)
    {
        cerr << "Usage: gpu_processing [input_file] [output_file]\n";
        return 1;
    }
    const int NUM_SIGNALS = 1024;
    const int SAMPLES = 4096;

    const int FFT_BINS = SAMPLES / 2 + 1;

    const float FS = 2048.0f;
    const float CUTOFF = 300.0f;

    const int TOTAL_SAMPLES = NUM_SIGNALS * SAMPLES;
    const int TOTAL_BINS = NUM_SIGNALS * FFT_BINS;

    // Load input dataset
    vector<float> input(TOTAL_SAMPLES);
    vector<float> output(TOTAL_SAMPLES);

    ifstream file(inputPath, ios::binary);

    if (!file)
    {
        cerr << "Cannot open signals.bin!" << endl;
        return 1;
    }

    file.read(
        reinterpret_cast<char*>(input.data()),
        TOTAL_SAMPLES * sizeof(float)
    );

    if (!file)
    {
        cerr << "Error reading input dataset!" << endl;
        return 1;
    }

    file.close();

    // Allocate GPU memory
    float* d_input = nullptr;
    float* d_output = nullptr;

    cufftComplex* d_frequency = nullptr;

    CUDA_CHECK(cudaMalloc(
        (void**)&d_input,
        TOTAL_SAMPLES * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_output,
        TOTAL_SAMPLES * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_frequency,
        TOTAL_BINS * sizeof(cufftComplex)
    ));

    // Create batched forward FFT plan
    int n = SAMPLES;

    cufftHandle forwardPlan;
    cufftHandle inversePlan;

    CUFFT_CHECK(cufftPlanMany(
        &forwardPlan,
        1,
        &n,
        nullptr, 1, SAMPLES,
        nullptr, 1, FFT_BINS,
        CUFFT_R2C,
        NUM_SIGNALS
    ));

    // Create batched inverse FFT plan
    CUFFT_CHECK(cufftPlanMany(
        &inversePlan,
        1,
        &n,
        nullptr, 1, FFT_BINS,
        nullptr, 1, SAMPLES,
        CUFFT_C2R,
        NUM_SIGNALS
    ));

    auto start = high_resolution_clock::now();

    // Transfer input data to GPU
    CUDA_CHECK(cudaMemcpy(
        d_input,
        input.data(),
        TOTAL_SAMPLES * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // Forward FFT
    CUFFT_CHECK(cufftExecR2C(
        forwardPlan,
        d_input,
        d_frequency
    ));

    // Frequency filtering kernel
    int threads = 256;

    int blocks = (TOTAL_BINS + threads - 1) / threads;

    frequencyFilter<<<blocks, threads>>>(
        d_frequency,
        SAMPLES,
        NUM_SIGNALS,
        FS,
        CUTOFF
    );

    CUDA_CHECK(cudaGetLastError());

    // Inverse FFT
    CUFFT_CHECK(cufftExecC2R(
        inversePlan,
        d_frequency,
        d_output
    ));

    // Normalize inverse FFT output
    int normalizeBlocks =
        (TOTAL_SAMPLES + threads - 1) / threads;

    normalizeOutput<<<normalizeBlocks, threads>>>(
        d_output,
        TOTAL_SAMPLES,
        SAMPLES
    );

    CUDA_CHECK(cudaGetLastError());

    // Transfer output back to CPU
    CUDA_CHECK(cudaMemcpy(
        output.data(),
        d_output,
        TOTAL_SAMPLES * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    auto end = high_resolution_clock::now();

    double elapsed = duration<double, milli>(
        end - start
    ).count();

    // Save filtered output
    ofstream outputFile(
        outputPath,
        ios::binary
    );

    if (!outputFile)
    {
        cerr << "Cannot create GPU output file!" << endl;
        return 1;
    }

    outputFile.write(
        reinterpret_cast<const char*>(output.data()),
        TOTAL_SAMPLES * sizeof(float)
    );

    outputFile.close();

    cout << "\nGPU processing completed!" << endl;

    cout << "GPU: NVIDIA CUDA" << endl;
    cout << "Signals processed: " << NUM_SIGNALS << endl;
    cout << "Samples per signal: " << SAMPLES << endl;
    cout << "Cutoff frequency: " << CUTOFF << " Hz" << endl;

    cout << "GPU pipeline time (including transfers): "
         << elapsed << " ms" << endl;

    cout << "Output saved: gpu_filtered.bin" << endl;

    // Cleanup
    cufftDestroy(forwardPlan);
    cufftDestroy(inversePlan);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_frequency);

    return 0;
}
