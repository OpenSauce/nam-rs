// tests/oracle/oracle.cpp
// Usage: oracle <model.nam> <input.json> <output.json>
//        oracle --prewarm-samples <model.nam>
// Reads input.json (a flat JSON array of numbers), runs the model after a fresh
// Reset, writes output.json (a flat JSON array). NAM_SAMPLE is double by default in
// NAMCore.
//
// By default the model is PREWARMED, which is NAMCore's own behaviour: Reset() runs
// prewarm() (unconditionally at v0.5.3; by default, and switchable, since v0.5.4).
// nam-rs's Model::from_nam prewarms too, so a default run matches it from the first
// sample; tests/prewarm.rs compares every sample. (Most of tests/parity.rs predates
// that and still skips the receptive field.) The raw WaveNet::new / Lstm::new
// constructors do not prewarm, so they differ from a default run over the startup
// transient. Every committed oracle fixture was generated this way except the
// expected_*_zero_init.json files.
//
// Set NAM_ORACLE_ZERO_INIT=1 to switch prewarm off and get zero-init streaming, which
// is what Model::from_nam_without_prewarm (and the raw constructors) reproduce from
// the first sample. The expected_*_zero_init.json fixtures were generated that way.
//
// The second form prints the model's GetPrewarmSamples() (a single integer) to stdout
// and exits: the reference for nam-rs's Model::prewarm_samples().
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "NAM/get_dsp.h"

// Parse a flat JSON array of numbers ("[1.0, -2, 3e-1]") into doubles.
// Tolerant: treats any of "[],\n\r\t " as separators between number tokens.
static std::vector<double> parse_json_array(const std::string& text)
{
  std::vector<double> out;
  std::string tok;
  auto flush = [&]() {
    if (!tok.empty()) { out.push_back(std::stod(tok)); tok.clear(); }
  };
  for (char c : text)
  {
    if (c == '[' || c == ']' || c == ',' || c == ' ' || c == '\n' || c == '\r' || c == '\t')
      flush();
    else
      tok.push_back(c);
  }
  flush();
  return out;
}

int main(int argc, char** argv)
{
  if (argc == 3 && std::string(argv[1]) == "--prewarm-samples")
  {
    try
    {
      std::unique_ptr<nam::DSP> model = nam::get_dsp(std::filesystem::path(argv[2]));
      if (!model) { std::fprintf(stderr, "get_dsp returned null\n"); return 1; }
      std::printf("%d\n", model->GetPrewarmSamples());
    }
    catch (const std::exception& e) { std::fprintf(stderr, "get_dsp failed: %s\n", e.what()); return 1; }
    return 0;
  }
  if (argc != 4)
  {
    std::fprintf(stderr, "usage: %s <model.nam> <input.json> <output.json>\n", argv[0]);
    std::fprintf(stderr, "       %s --prewarm-samples <model.nam>\n", argv[0]);
    return 2;
  }

  // Load input.
  std::ifstream in(argv[2]);
  if (!in) { std::fprintf(stderr, "cannot open input %s\n", argv[2]); return 1; }
  std::stringstream ss; ss << in.rdbuf();
  std::vector<double> input = parse_json_array(ss.str());
  const int n = static_cast<int>(input.size());

  // Opt-in zero-init: while this guard lives, every DSP constructed below (submodels
  // and condition DSPs included) starts with prewarm-on-reset off.
  const char* zero_init_env = std::getenv("NAM_ORACLE_ZERO_INIT");
  const bool zero_init = zero_init_env != nullptr && std::string(zero_init_env) == "1";
  nam::ScopedPrewarmOnResetDefault prewarm_default(!zero_init);

  // Load model.
  std::unique_ptr<nam::DSP> model;
  try { model = nam::get_dsp(std::filesystem::path(argv[1])); }
  catch (const std::exception& e) { std::fprintf(stderr, "get_dsp failed: %s\n", e.what()); return 1; }
  if (!model) { std::fprintf(stderr, "get_dsp returned null\n"); return 1; }

  // Fresh Reset sized to the whole buffer. Reset() prewarms unless zero-init was asked for.
  std::vector<double> output(static_cast<size_t>(n), 0.0);
  model->SetPrewarmOnReset(!zero_init);
  model->Reset(model->GetExpectedSampleRate(), n > 0 ? n : 1);
  if (n > 0)
  {
    double* inPtr = input.data();
    double* outPtr = output.data();
    model->process(&inPtr, &outPtr, n);
  }

  // Write output as a flat JSON array of f32-precision values (the crate runs f32).
  // max_digits10 (9 for float) is what it takes for every f32 to survive the trip
  // through text; the stream's default of 6 significant digits rounds them.
  std::ofstream of(argv[3]);
  if (!of) { std::fprintf(stderr, "cannot open output %s\n", argv[3]); return 1; }
  of << std::setprecision(std::numeric_limits<float>::max_digits10);
  of << "[";
  for (int i = 0; i < n; ++i)
  {
    if (i) of << ", ";
    of << static_cast<float>(output[static_cast<size_t>(i)]);
  }
  of << "]";
  return 0;
}
