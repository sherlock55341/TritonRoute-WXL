// From the repository root, compile and run in a fresh fixture directory.
// mkdir -p build
// test_dir=$(mktemp -d build/router-config-test.XXXXXX)
// c++ -std=c++17 -Wall -Wextra -Werror -O2 -DNDEBUG -Isrc src/RouterConfig.cpp tools/tests/router_config_test.cpp -o "$test_dir/router_config_test"
// (cd "$test_dir" && ./router_config_test)

#include "RouterConfig.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

fr::RouterConfig parse(std::initializer_list<const char*> arguments) {
  std::vector<std::string> storage{"TritonRoute"};
  storage.insert(storage.end(), arguments.begin(), arguments.end());
  std::vector<char*> argv;
  for (auto& argument : storage) argv.push_back(argument.data());
  argv.push_back(nullptr);
  return fr::readRouterConfig(static_cast<int>(storage.size()), argv.data());
}

void writeParams(const char* name, const char* content) {
  std::ofstream stream(name, std::ios::binary);
  stream << content;
  stream.close();
  require(static_cast<bool>(stream), "could not write parameter fixture");
}

void requireRejected(std::initializer_list<const char*> arguments, const char* message) {
  try {
    parse(arguments);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(message);
}

void checkDefaults() {
  const auto config = parse({"-lef", "input.lef", "-def", "input.def"});
  require(config.lefFile == "input.lef" && config.defFile == "input.def",
          "CLI input paths changed");
  require(config.guideFile.empty() && config.outputFile.empty() && config.taOutputFile.empty()
              && config.guideOutputFile.empty() && config.mazeOutputFile.empty()
              && config.drcReportFile.empty() && config.cmapFile.empty()
              && config.processNode.empty(),
          "default paths or process node changed");
  const auto& settings = config.settings;
  constexpr int minLayer = std::numeric_limits<int>::min();
  constexpr int maxLayer = std::numeric_limits<int>::max();
  require(settings.threads == 1 && settings.verbose == 1 && settings.endIteration == 80
              && settings.seed == -1 && settings.orderK == 0.,
          "default router settings changed");
  require(settings.prefWireBottomLayer == maxLayer && settings.prefWireTopLayer == minLayer
              && settings.nonPrefWireBottomLayer == maxLayer && settings.nonPrefWireTopLayer == minLayer
              && settings.viaBottomLayer == maxLayer && settings.viaTopLayer == minLayer
              && settings.viaInPinBottomLayer == maxLayer && settings.viaInPinTopLayer == maxLayer,
          "default layer bounds changed");
}

void checkCommandLine() {
  const auto config = parse({"-lef", "first.lef", "-lef", " a:b c ", "-def", "input.def",
                             "-guide", "route.guide", "-output", "ignored.def", "-output", "out:def",
                             "-threads", " +3tail", "-threads", "nondigit", "-verbose", "-1trailing"});
  require(config.lefFile == " a:b c " && config.defFile == "input.def"
              && config.guideFile == "route.guide" && config.outputFile == "out:def",
          "CLI spelling, last occurrence, or literal value changed");
  require(config.settings.threads == 3 && config.settings.verbose == -1,
          "CLI integer prefix or invalid-thread assignment changed");
  require(parse({"-threads", "-5tail", "-verbose", "garbage"}).settings.threads == -5,
          "CLI signed thread count changed at parse time");
  require(parse({"-lef", "input.lef", "-verbose", "garbage"}).settings.verbose == 0,
          "CLI nonnumeric verbosity changed at parse time");
}

void checkParameterFile() {
  writeParams("values.params", "# comment\n\n"
      "lef:ignored\n"
      "lef: a:b c \n"
      R"(def:input.def
guide:optional.guide
outputTA:tracks.def
output:out.def
outputguide:updated.guide
outputMaze:maze.log
outputDRC:drc.rpt
outputCMap:congestion.map
threads: +3tail
verbose:-7more
dbProcessNode:N16_11m_2xa1xd3xe2y2r_utrdl
drouteOnGridOnlyPrefWireBottomLayerNum:-10
drouteOnGridOnlyPrefWireTopLayerNum:11
drouteOnGridOnlyNonPrefWireBottomLayerNum:-12
drouteOnGridOnlyNonPrefWireTopLayerNum:13
drouteOnGridOnlyViaBottomLayerNum:-14
drouteOnGridOnlyViaTopLayerNum:15
drouteViaInPinBottomLayerNum:-16
drouteViaInPinTopLayerNum:17
drouteEndIterNum:-2
OR_SEED:-9
OR_K: -2.5e-1tail
LEF:ignored
 lef:ignored
lef :ignored
unknown:ignored)");
  const auto config = parse({"values.params"});
  require(config.lefFile == " a:b c " && config.defFile == "input.def"
              && config.guideFile == "optional.guide" && config.taOutputFile == "tracks.def"
              && config.outputFile == "out.def" && config.guideOutputFile == "updated.guide"
              && config.mazeOutputFile == "maze.log" && config.drcReportFile == "drc.rpt"
              && config.cmapFile == "congestion.map"
              && config.processNode == "N16_11m_2xa1xd3xe2y2r_utrdl",
          "parameter spelling, last occurrence, or literal path changed");
  const auto& settings = config.settings;
  require(settings.threads == 3 && settings.verbose == -7 && settings.endIteration == -2
              && settings.seed == -9 && settings.orderK == -0.25,
          "parameter numeric prefix or sign changed");
  require(settings.prefWireBottomLayer == -10 && settings.prefWireTopLayer == 11
              && settings.nonPrefWireBottomLayer == -12 && settings.nonPrefWireTopLayer == 13
              && settings.viaBottomLayer == -14 && settings.viaTopLayer == 15
              && settings.viaInPinBottomLayer == -16 && settings.viaInPinTopLayer == 17,
          "parameter layer spelling or mapping changed");
}

void checkParameterCount() {
  writeParams("duplicate.params", "lef:one\nlef:two\nlef:three\nlef:four\nlef:five");
  require(parse({"duplicate.params"}).lefFile == "five",
          "recognized duplicate parameters should count individually");
  writeParams("short.params", "lef:a\ndef:b\nguide:c\noutput:d\nverbose:2\nunknown:ignored\n");
  requireRejected({"short.params"}, "verbose or unknown parameter counted toward the minimum");
  writeParams("numeric.params", "lef:a\ndef:b\nthreads:garbage\nOR_SEED:\nOR_K:garbage\n");
  const auto settings = parse({"numeric.params"}).settings;
  require(settings.threads == 0 && settings.seed == 0 && settings.orderK == 0.,
          "parameter nonnumeric and empty numeric values changed at parse time");
}

void checkLegacyFileValues() {
  writeParams("bare.params", "lef\ndef\nguide\noutput\nthreads");
  const auto bare = parse({"bare.params"});
  require(bare.lefFile == "lef" && bare.defFile == "def" && bare.guideFile == "guide"
              && bare.outputFile == "output" && bare.settings.threads == 0,
          "legacy bare parameter keys changed");
  writeParams("crlf.params", "lef:input.lef\r\ndef:input.def\r\nguide:route.guide\r\n"
                              "output:out.def\r\nthreads:2\r\n");
  const auto crlf = parse({"crlf.params"});
  require(crlf.lefFile == "input.lef\r" && crlf.settings.threads == 2,
          "legacy literal CRLF values changed");
  writeParams("nonfinite.params", "lef:a\ndef:b\nguide:c\noutput:d\nOR_K:nan\n");
  require(std::isnan(parse({"nonfinite.params"}).settings.orderK),
          "legacy atof behavior changed at parse time");
}

void checkReadOnlyFile() {
  namespace fs = std::filesystem;
  fs::remove("readonly.params");
  writeParams("readonly.params", "lef:a\ndef:b\nguide:c\noutput:d\nthreads:3\n");
  fs::permissions("readonly.params", fs::perms::owner_read);
  require(parse({"readonly.params"}).settings.threads == 3,
          "valid parameter file should only require read permission");
}

void checkRejectedArguments() {
  requireRejected({}, "an invocation with no arguments was accepted");
  requireRejected({"nonexistent.params"}, "missing parameter file was accepted");
  requireRejected({"-lef", "input.lef", "-guide"}, "missing CLI operand was accepted");
  requireRejected({"-outputguide", "output.guide"}, "parameter-only spelling was accepted as a CLI flag");
  requireRejected({"--threads", "2"}, "unexpected CLI spelling was accepted");
}

}  // namespace

int main() {
  try {
    checkDefaults();
    checkCommandLine();
    checkParameterFile();
    checkParameterCount();
    checkLegacyFileValues();
    checkReadOnlyFile();
    checkRejectedArguments();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
