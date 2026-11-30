// tests/oracle/bench.cpp
// Times NAM Core's DSP::process the way examples/bench_compare.rs times nam-rs:
// same signal, same warm-up, same block loop, one steady_clock pair per block.
//
//   nam_bench_<variant> <model.nam> <block> <samples> <out.f32> [--fast-tanh]
//   nam_bench_<variant> --signal <samples> <out.f32>
//
// Prints "median_us p99_us mean_us" per sample and writes the timed output as
// little-endian f32. The timer is at NAM Core's public API, which takes double
// (NAM_SAMPLE) and runs float inside, so it includes that conversion each way.
// Reset(rate, block) prewarms in chunks of `block`; nam-rs prewarms once at load.
// --signal writes the input, so bench.sh can check both sides feed the same one.
// tests/oracle/bench.sh builds every variant and runs the whole matrix.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "NAM/activations.h"
#include "NAM/get_dsp.h"

static constexpr int kWarmup = 49152;

// Must match signal() in examples/bench_compare.rs: computed in double, rounded to float.
static float signal(int i)
{
  const double t = i / 48000.0;
  const double tau = 2.0 * std::numbers::pi;
  return static_cast<float>(0.4 * std::sin(tau * 110.0 * t) + 0.1 * std::sin(tau * 1234.5 * t));
}

static bool write_f32(const char* path, const std::vector<float>& samples)
{
  std::ofstream of(path, std::ios::binary);
  for (float s : samples)
  {
    uint32_t bits;
    std::memcpy(&bits, &s, 4);
    unsigned char le[4];
    for (int k = 0; k < 4; ++k)
      le[k] = static_cast<unsigned char>(bits >> (8 * k));
    of.write(reinterpret_cast<const char*>(le), 4);
  }
  return static_cast<bool>(of);
}

int main(int argc, char** argv)
{
  if (argc == 4 && std::strcmp(argv[1], "--signal") == 0)
  {
    const int n = std::atoi(argv[2]);
    std::vector<float> samples(static_cast<size_t>(std::max(n, 0)));
    for (int i = 0; i < n; ++i)
      samples[static_cast<size_t>(i)] = signal(i);
    return write_f32(argv[3], samples) ? 0 : 1;
  }
  if (argc < 5 || argc > 6 || (argc == 6 && std::strcmp(argv[5], "--fast-tanh") != 0))
  {
    std::fprintf(stderr,
                 "usage: %s <model.nam> <block> <samples> <out.f32> [--fast-tanh]\n"
                 "       %s --signal <samples> <out.f32>\n",
                 argv[0], argv[0]);
    return 2;
  }
  const int block = std::atoi(argv[2]);
  const int samples = std::atoi(argv[3]);
  if (block <= 0 || samples <= 0 || kWarmup % block != 0 || samples % block != 0)
  {
    std::fprintf(stderr, "block must divide %d and the sample count\n", kWarmup);
    return 2;
  }
  if (argc == 6)
    nam::activations::Activation::enable_fast_tanh();
  else
    nam::activations::Activation::disable_fast_tanh();

  std::unique_ptr<nam::DSP> model;
  try
  {
    model = nam::get_dsp(std::filesystem::path(argv[1]));
  }
  catch (const std::exception& e)
  {
    std::fprintf(stderr, "get_dsp failed: %s\n", e.what());
    return 1;
  }
  if (!model)
  {
    std::fprintf(stderr, "get_dsp returned null\n");
    return 1;
  }
  model->Reset(model->GetExpectedSampleRate(), block);

  const int total = kWarmup + samples;
  std::vector<NAM_SAMPLE> input(static_cast<size_t>(total));
  std::vector<NAM_SAMPLE> output(static_cast<size_t>(total), 0.0);
  for (int i = 0; i < total; ++i)
    input[static_cast<size_t>(i)] = static_cast<NAM_SAMPLE>(signal(i));

  for (int i = 0; i < kWarmup; i += block)
  {
    NAM_SAMPLE* in = input.data() + i;
    NAM_SAMPLE* out = output.data() + i;
    model->process(&in, &out, block);
  }
  const int blocks = samples / block;
  std::vector<int64_t> ns(static_cast<size_t>(blocks));
  for (int b = 0; b < blocks; ++b)
  {
    NAM_SAMPLE* in = input.data() + kWarmup + b * block;
    NAM_SAMPLE* out = output.data() + kWarmup + b * block;
    const auto start = std::chrono::steady_clock::now();
    model->process(&in, &out, block);
    const auto stop = std::chrono::steady_clock::now();
    ns[static_cast<size_t>(b)] = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
  }

  std::vector<float> timed(static_cast<size_t>(samples));
  for (int i = 0; i < samples; ++i)
    timed[static_cast<size_t>(i)] = static_cast<float>(output[static_cast<size_t>(kWarmup + i)]);
  if (!write_f32(argv[4], timed))
  {
    std::fprintf(stderr, "cannot write %s\n", argv[4]);
    return 1;
  }

  double mean = 0.0;
  for (int64_t v : ns)
    mean += static_cast<double>(v);
  mean /= blocks;
  std::sort(ns.begin(), ns.end());
  auto pick = [&](double q) {
    return static_cast<double>(ns[static_cast<size_t>(std::lround((blocks - 1) * q))]);
  };
  auto per_sample = [&](double v) { return v / block / 1000.0; };
  std::printf("%.4f %.4f %.4f\n", per_sample(pick(0.5)), per_sample(pick(0.99)), per_sample(mean));
  return 0;
}
