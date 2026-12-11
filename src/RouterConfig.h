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

#ifndef TRITONROUTE_ROUTER_CONFIG_H
#define TRITONROUTE_ROUTER_CONFIG_H

#include <limits>
#include <string>

namespace fr {

// Layer numbers index the technology's layer table. Inverted on-grid ranges
// disable those restrictions until the input selects a range.
struct RouterSettings {
  int threads = 1;
  static constexpr int defaultVerbosity = 1;
  int verbose = defaultVerbosity;
  int endIteration = 80;
  int seed = -1;
  double orderK = 0;
  int prefWireBottomLayer = std::numeric_limits<int>::max();
  int prefWireTopLayer = std::numeric_limits<int>::min();
  int nonPrefWireBottomLayer = std::numeric_limits<int>::max();
  int nonPrefWireTopLayer = std::numeric_limits<int>::min();
  int viaBottomLayer = std::numeric_limits<int>::max();
  int viaTopLayer = std::numeric_limits<int>::min();
  int viaInPinBottomLayer = std::numeric_limits<int>::max();
  int viaInPinTopLayer = std::numeric_limits<int>::max();
};

struct RouterConfig {
  std::string lefFile;
  std::string defFile;
  std::string guideFile;
  std::string outputFile;
  std::string taOutputFile;
  std::string guideOutputFile;
  std::string mazeOutputFile;
  std::string drcReportFile;
  std::string cmapFile;
  std::string processNode;
  RouterSettings settings;
};

// A single argument names a parameter file. Other invocations use option/value
// pairs. Parsing owns its result and throws std::invalid_argument on failure.
RouterConfig readRouterConfig(int argc, char* const argv[]);

} // namespace fr

#endif
