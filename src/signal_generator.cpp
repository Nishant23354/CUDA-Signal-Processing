
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <string>

using namespace std;

int main(int argc, char* argv[])
{
    const string outputPath = argc > 1 ? argv[1] : "signals.bin";
    if (argc > 2)
    {
        cerr << "Usage: signal_generator [output_file]\n";
        return 1;
    }
    const int NUM_SIGNALS = 1024;
    const int SAMPLES = 4096;
    const float FS = 2048.0f;

    vector<float> signals(NUM_SIGNALS * SAMPLES);

    mt19937 generator(42);
    normal_distribution<float> noise(0.0f, 0.1f);

    for (int s = 0; s < NUM_SIGNALS; s++)
    {
        for (int n = 0; n < SAMPLES; n++)
        {
            float t = n / FS;

            float signal =
                sinf(2.0f * M_PI * 50.0f * t) +
                0.5f * sinf(2.0f * M_PI * 200.0f * t) +
                0.3f * sinf(2.0f * M_PI * 500.0f * t);

            signal += noise(generator);

            signals[s * SAMPLES + n] = signal;
        }
    }

    ofstream output(outputPath, ios::binary);

    if (!output)
    {
        cerr << "Error creating signals.bin" << endl;
        return 1;
    }

    output.write(
        reinterpret_cast<const char*>(signals.data()),
        signals.size() * sizeof(float)
    );

    output.close();

    cout << "Signal generation completed!" << endl;
    cout << "Number of signals: " << NUM_SIGNALS << endl;
    cout << "Samples per signal: " << SAMPLES << endl;
    cout << "Total samples: " << signals.size() << endl;
    cout << "Binary dataset saved: signals.bin" << endl;

    return 0;
}
