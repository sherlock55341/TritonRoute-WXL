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

#include <iostream>
#include "global.h"
#include "FlexRoute.h"
#include "RouterConfig.h"
#include "io/io.h"
#include "pa/FlexPA.h"
#include "ta/FlexTA.h"
#include "dr/FlexDR.h"
#include "gr/FlexGR.h"
#include "rp/FlexRP.h"

using namespace std;
using namespace fr;

namespace {

// Copy startup settings once while routing stages still read the legacy globals.
void configureRouter(const fr::RouterConfig& config) {
  DEF_FILE = config.defFile;
  REF_OUT_FILE = config.defFile;
  OUT_FILE = config.outputFile;
  OUTTA_FILE = config.taOutputFile;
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

void FlexRoute::init(const RouterConfig& config) {
  io::Parser parser(getDesign());
  parser.readLefDef(config.lefFile, config.defFile);
  const bool hasInputGuide = !config.guideFile.empty();
  if (hasInputGuide) {
    parser.readGuide(config.guideFile);
  }
  parser.postProcess(hasInputGuide);
  FlexPA pa(getDesign());
  pa.main();
  if (hasInputGuide) {
    parser.postProcessGuide(config.guideOutputFile);
  }
  // GR-related
  parser.initRPin();
}

void FlexRoute::prep() {
  FlexRP rp(getDesign(), getDesign()->getTech());
  rp.main();
}

void FlexRoute::generateGuide(const RouterConfig& config) {
  const string guidePath = config.guideOutputFile.empty() ? "./route.guide" : config.guideOutputFile;
  {
    FlexGR globalRouter(getDesign());
    globalRouter.main(guidePath);
  }

  io::Parser parser(getDesign());
  parser.readGuide(guidePath);
  parser.initDefaultVias(/*generateVias=*/true);
  parser.writeRefDef();
  parser.postProcessGuide(guidePath);
}

void FlexRoute::ta() {
  FlexTA ta(getDesign());
  ta.main();
  io::Writer writer(getDesign());
  writer.writeFromTA();
}

void FlexRoute::dr() {
  FlexDR dr(getDesign());
  dr.main();
}

void FlexRoute::endFR() {
  io::Writer writer(getDesign());
  writer.writeFromDR();
  if (REF_OUT_FILE != DEF_FILE) {
    remove(REF_OUT_FILE.c_str());
  }
}

int FlexRoute::main(const RouterConfig& config) {
  configureRouter(config);
  init(config);
  if (config.guideFile.empty()) {
    generateGuide(config);
  }
  prep();
  ta();
  dr();
  endFR();
  return 0;
}
