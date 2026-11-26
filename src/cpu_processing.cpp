
#include <iostream>
#include <fstream>
#include <vector>
#include <complex>
#include <chrono>
#include <string>
#include <fftw3.h>

using namespace std;
using namespace chrono;

int main(int argc, char* argv[])
{
    const string inputPath = argc > 1 ? argv[1] : "signals.bin";
    const string outputPath = argc > 2 ? argv[2] : "cpu_filtered.bin";
    if (argc > 3)
    {
        cerr << "Usage: cpu_processing [input_file] [output_file]\n";
        return 1;
    }
    const int NUM_SIGNALS = 1024;
    const int SAMPLES = 4096;
    const float FS = 2048.0f;
    const float CUTOFF = 300.0f;

    const int FFT_SIZE = SAMPLES / 2 + 1;

    // Load input dataset
    vector<float> input(NUM_SIGNALS * SAMPLES);

    ifstream file(inputPath, ios::binary);

    if (!file)
    {
        cerr << "Cannot open input dataset!" << endl;
        return 1;
    }

    file.read(
        reinterpret_cast<char*>(input.data()),
        input.size() * sizeof(float)
    );

    if (!file)
    {
        cerr << "Error reading input dataset!" << endl;
        return 1;
    }

    file.close();

    // Allocate FFTW memory
    float* in = fftwf_alloc_real(SAMPLES);
    float* out = fftwf_alloc_real(SAMPLES);

    fftwf_complex* freq = fftwf_alloc_complex(FFT_SIZE);

    // Create FFT plans
    fftwf_plan forward = fftwf_plan_dft_r2c_1d(
        SAMPLES, in, freq, FFTW_ESTIMATE
    );

    fftwf_plan inverse = fftwf_plan_dft_c2r_1d(
        SAMPLES, freq, out, FFTW_ESTIMATE
    );

    // Output dataset
    vector<float> filtered(NUM_SIGNALS * SAMPLES);

    auto start = high_resolution_clock::now();

    // Process all signals
    for (int s = 0; s < NUM_SIGNALS; s++)
    {
        int offset = s * SAMPLES;

        // Copy signal into FFTW input
        for (int n = 0; n < SAMPLES; n++)
            in[n] = input[offset + n];

        // Forward FFT
        fftwf_execute(forward);

        // Low-pass filtering
        for (int k = 0; k < FFT_SIZE; k++)
        {
            float frequency = k * FS / SAMPLES;

            if (frequency > CUTOFF)
            {
                freq[k][0] = 0.0f;
                freq[k][1] = 0.0f;
            }
        }

        // Inverse FFT
        fftwf_execute(inverse);

        // Normalize and store output
        for (int n = 0; n < SAMPLES; n++)
            filtered[offset + n] = out[n] / SAMPLES;
    }

    auto end = high_resolution_clock::now();

    double elapsed = duration<double, milli>(
        end - start
    ).count();

    // Save filtered dataset
    ofstream output(outputPath, ios::binary);

    output.write(
        reinterpret_cast<const char*>(filtered.data()),
        filtered.size() * sizeof(float)
    );

    output.close();

    cout << "CPU processing completed!" << endl;
    cout << "Signals processed: " << NUM_SIGNALS << endl;
    cout << "Samples per signal: " << SAMPLES << endl;
    cout << "Cutoff frequency: " << CUTOFF << " Hz" << endl;
    cout << "CPU processing time: " << elapsed << " ms" << endl;

    fftwf_destroy_plan(forward);
    fftwf_destroy_plan(inverse);

    fftwf_free(in);
    fftwf_free(out);
    fftwf_free(freq);

    return 0;
}
