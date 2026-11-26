# CUDA Batched Signal Processing

This project generates and filters a batch of synthetic signals using a low-pass filter. The CPU implementation uses FFTW; the GPU implementation uses NVIDIA CUDA, cuFFT batched real-to-complex/complex-to-real transforms, and CUDA kernels to remove frequencies above the cutoff and normalize the inverse transform.

## Workload

- 1,024 signals, each with 4,096 float32 samples (4,194,304 samples total)
- Sampling frequency: 2,048 Hz
- Synthetic tones at 50 Hz, 200 Hz, and 500 Hz, with Gaussian noise
- Low-pass cutoff: 300 Hz (the 50 Hz and 200 Hz components are retained; 500 Hz is removed)

The generator uses a fixed random seed, so it produces a repeatable dataset.

## Requirements

- C++ compiler (g++)
- FFTW3 single-precision development library for the CPU version
- NVIDIA CUDA Toolkit and a CUDA-capable GPU for the GPU version

## Build and run

Run commands from the project directory. The programs accept optional file paths; defaults are shown below.

```bash
g++ -O2 src/signal_generator.cpp -o signal_generator
./signal_generator
# Or provide an output path: ./signal_generator path/to/signals.bin

g++ -O2 src/cpu_processing.cpp -o cpu_processing -lfftw3f
./cpu_processing
# Or provide paths: ./cpu_processing input.bin output.bin

nvcc -O2 src/gpu_processing.cu -o gpu_processing -lcufft
./gpu_processing
# Or provide paths: ./gpu_processing input.bin output.bin
```

Install FFTW on Debian/Ubuntu with `sudo apt-get install libfftw3-dev`. The output files are binary arrays of float32 values. The `.gitignore` excludes generated `.bin` data and compiled executables, so the dataset can be regenerated locally.

## Execution evidence and results

The `results/` folder contains plots from the project run: signal input, frequency spectrum, filtering comparison, and a CPU/GPU performance comparison. The recorded run used an NVIDIA Tesla T4 and CUDA 13.0. The original run notes report CPU processing around 28.60 ms and GPU pipeline processing around 8.83 ms (about 3.24x); the timings are preliminary and not a fully equivalent benchmark, since they use different timing scopes. The recorded CPU/GPU output comparison reports maximum absolute error `9.536743e-07`, mean absolute error `1.2493115e-07`, and RMSE `1.6079551e-07`.

These performance and accuracy values describe the recorded run associated with the supplied plots; they are hardware- and environment-dependent.

## Repository contents

- `src/signal_generator.cpp`: deterministic synthetic dataset generator
- `src/cpu_processing.cpp`: FFTW CPU reference implementation
- `src/gpu_processing.cu`: CUDA/cuFFT implementation
- `results/`: execution plots
- `data/`: placeholder for optional input data (generated input is not committed)



