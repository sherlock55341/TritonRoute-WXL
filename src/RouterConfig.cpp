/* Authors: Lutong Wang and Bangqi Xu */
/*
 * Copyright (c) 2019, The Regents of the University of California
 * All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the University nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE REGENTS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "RouterConfig.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace fr {
namespace {

enum class InputStyle { commandLine, parameterFile };

bool setCommonOption(RouterConfig& config, std::string_view key,
                     const std::string& value, InputStyle style) {
  if (key == "lef") {
    config.lefFile = value;
  } else if (key == "def") {
    config.defFile = value;
  } else if (key == "guide") {
    config.guideFile = value;
  } else if (key == "output") {
    config.outputFile = value;
  } else if (key == "verbose") {
    config.settings.verbose = std::atoi(value.c_str());
  } else if (key == "threads") {
    // A failed CLI scan keeps the previous value. Parameter files use atoi.
    if (style == InputStyle::commandLine) {
      std::sscanf(value.c_str(), "%d", &config.settings.threads);
    } else {
      config.settings.threads = std::atoi(value.c_str());
    }
  } else {
    return false;
  }
  return true;
}

bool setFileOption(RouterConfig& config, std::string_view key, const std::string& value) {
  if (setCommonOption(config, key, value, InputStyle::parameterFile)) {
    return true;
  }
  if (key == "outputTA") {
    config.taOutputFile = value;
  } else if (key == "outputguide") {
    config.guideOutputFile = value;
  } else if (key == "outputMaze") {
    config.mazeOutputFile = value;
  } else if (key == "outputDRC") {
    config.drcReportFile = value;
  } else if (key == "outputCMap") {
    config.cmapFile = value;
  } else if (key == "dbProcessNode") {
    config.processNode = value;
  } else if (key == "OR_K") {
    config.settings.orderK = std::atof(value.c_str());
  } else {
    static constexpr struct {
      std::string_view name;
      int RouterSettings::*field;
    } integers[] = {
      {"drouteOnGridOnlyPrefWireBottomLayerNum", &RouterSettings::prefWireBottomLayer},
      {"drouteOnGridOnlyPrefWireTopLayerNum", &RouterSettings::prefWireTopLayer},
      {"drouteOnGridOnlyNonPrefWireBottomLayerNum", &RouterSettings::nonPrefWireBottomLayer},
      {"drouteOnGridOnlyNonPrefWireTopLayerNum", &RouterSettings::nonPrefWireTopLayer},
      {"drouteOnGridOnlyViaBottomLayerNum", &RouterSettings::viaBottomLayer},
      {"drouteOnGridOnlyViaTopLayerNum", &RouterSettings::viaTopLayer},
      {"drouteViaInPinBottomLayerNum", &RouterSettings::viaInPinBottomLayer},
      {"drouteViaInPinTopLayerNum", &RouterSettings::viaInPinTopLayer},
      {"drouteEndIterNum", &RouterSettings::endIteration},
      {"OR_SEED", &RouterSettings::seed},
    };
    for (const auto& option : integers) {
      if (key == option.name) {
        config.settings.*option.field = std::atoi(value.c_str());
        return true;
      }
    }
    return false;
  }
  return true;
}

RouterConfig readParameterFile(const char* filename) {
  std::ifstream input(filename);
  RouterConfig config;
  int countedFields = 0;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') {
      continue;
    }
    const auto colon = line.find(':');
    const auto key = line.substr(0, colon);
    // Legacy parameter files use the whole line as the value for a bare key.
    const auto value = colon == std::string::npos ? line : line.substr(colon + 1);
    if (setFileOption(config, key, value) && key != "verbose") {
      ++countedFields;
    }
  }
  // The file format counts occurrences, including repeated fields.
  if (countedFields < 5 || input.bad()) {
    throw std::invalid_argument("Error reading param file!!!");
  }
  return config;
}

} // namespace

RouterConfig readRouterConfig(int argc, char* const argv[]) {
  if (argc == 2) {
    return readParameterFile(argv[1]);
  }
  if (argc < 2) {
    throw std::invalid_argument("Error: usage ./TritonRoute -lef <LEF_FILE> -def <DEF_FILE> "
                                "-guide <GUIDE_FILE> -output <OUTPUT_DEF>");
  }

  RouterConfig config;
  for (int i = 1; i < argc; i += 2) {
    const std::string_view flag(argv[i]);
    if (i + 1 == argc) {
      throw std::invalid_argument("Error: missing value for " + std::string(flag));
    }
    if (flag.empty() || flag.front() != '-' ||
        !setCommonOption(config, flag.substr(1), argv[i + 1], InputStyle::commandLine)) {
      throw std::invalid_argument("ERROR: Illegal command line option: " + std::string(flag));
    }
  }
  return config;
}

} // namespace fr
