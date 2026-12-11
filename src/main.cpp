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

#include <chrono>
#include <iostream>
#include <stdexcept>

#include "FlexRoute.h"
#include "RouterConfig.h"
#include "global.h"

namespace {

// Copy startup settings once while routing stages still read the legacy globals.
void configureRouter(const fr::RouterConfig& config) {
  LEF_FILE = config.lefFile;
  DEF_FILE = config.defFile;
  REF_OUT_FILE = config.defFile;
  GUIDE_FILE = config.guideFile;
  OUT_FILE = config.outputFile;
  OUTTA_FILE = config.taOutputFile;
  OUTGUIDE_FILE = config.guideOutputFile;
  OUT_MAZE_FILE = config.mazeOutputFile;
  DRC_RPT_FILE = config.drcReportFile;
  CMAP_FILE = config.cmapFile;
  DBPROCESSNODE = config.processNode;
  const auto& settings = config.settings;
  MAX_THREADS = settings.threads;
  VERBOSE = settings.verbose;
  END_ITERATION = settings.endIteration;
  OR_SEED = settings.seed;
  OR_K = settings.orderK;
  ONGRIDONLY_WIRE_PREF_BOTTOMLAYERNUM = settings.prefWireBottomLayer;
  ONGRIDONLY_WIRE_PREF_TOPLAYERNUM = settings.prefWireTopLayer;
  ONGRIDONLY_WIRE_NONPREF_BOTTOMLAYERNUM = settings.nonPrefWireBottomLayer;
  ONGRIDONLY_WIRE_NONPREF_TOPLAYERNUM = settings.nonPrefWireTopLayer;
  ONGRIDONLY_VIA_BOTTOMLAYERNUM = settings.viaBottomLayer;
  ONGRIDONLY_VIA_TOPLAYERNUM = settings.viaTopLayer;
  VIAINPIN_BOTTOMLAYERNUM = settings.viaInPinBottomLayer;
  VIAINPIN_TOPLAYERNUM = settings.viaInPinTopLayer;
}

} // namespace

int main(int argc, char** argv) {
  using Clock = std::chrono::high_resolution_clock;
  const auto start = Clock::now();
  try {
    configureRouter(fr::readRouterConfig(argc, argv));
  } catch (const std::invalid_argument& error) {
    std::cout << error.what() << std::endl;
    return 2;
  }

  fr::FlexRoute router;
  const int status = router.main();
  if (VERBOSE > 0) {
    const std::chrono::duration<double> elapsed = Clock::now() - start;
    std::cout << "\nRuntime taken (hrt): " << elapsed.count() << std::endl;
  }
  return status;
}
