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
#include <sstream>
#include <chrono>
#include "global.h"
#include "FlexTA.h"
#include "db/infra/frTime.h"
#include <algorithm>
#include <omp.h>

using namespace std;
using namespace fr;
using namespace boost::polygon::operators;

int FlexTAWorker::main() {
  using namespace std::chrono;
  high_resolution_clock::time_point t0 = high_resolution_clock::now();
  if (verbosity > 1) {
    stringstream ss;
    //cout <<endl <<"start TA worker (BOX/LAYER) " <<routeBox <<" " <<layerNum <<endl;
    ss <<endl <<"start TA worker (BOX) ("
       <<routeBox.left()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
       <<routeBox.bottom() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ("
       <<routeBox.right()  * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
       <<routeBox.top()    * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ";
    if (getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
      ss <<"H";
    } else {
      ss <<"V";
    }
    ss <<endl;
    cout <<ss.str();
  }


  init();
  high_resolution_clock::time_point t1 = high_resolution_clock::now();
  assign();
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  end();
  high_resolution_clock::time_point t3 = high_resolution_clock::now();

  duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);
  duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);
  duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);

  if (verbosity > 1) {
    stringstream ss;
    ss   <<"time (INIT/ASSIGN/POST) " <<time_span0.count() <<" " 
                                      <<time_span1.count() <<" "
                                      <<time_span2.count() <<" "
                                      <<endl;
    cout <<ss.str() <<flush;
  }
  return 0;
}

int FlexTAWorker::main_mt() {
  using namespace std::chrono;
  high_resolution_clock::time_point t0 = high_resolution_clock::now();
  if (verbosity > 1) {
    stringstream ss;
    //cout <<endl <<"start TA worker (BOX/LAYER) " <<routeBox <<" " <<layerNum <<endl;
    ss <<endl <<"start TA worker (BOX) ("
       <<routeBox.left()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
       <<routeBox.bottom() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ("
       <<routeBox.right()  * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
       <<routeBox.top()    * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ";
    if (getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
      ss <<"H";
    } else {
      ss <<"V";
    }
    ss <<endl;
    cout <<ss.str();
  }


  init();
  high_resolution_clock::time_point t1 = high_resolution_clock::now();
  assign();
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  high_resolution_clock::time_point t3 = high_resolution_clock::now();

  duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);
  duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);
  duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);

  if (verbosity > 1) {
    stringstream ss;
    ss   <<"time (INIT/ASSIGN/POST) " <<time_span0.count() <<" " 
                                      <<time_span1.count() <<" "
                                      <<time_span2.count() <<" "
                                      <<endl;
    cout <<ss.str() <<flush;
  }
  return 0;
}

int FlexTA::initTA_helper(int iter, int size, int offset, bool isH, int &numPanels) {
  auto* block = getDesign()->getTopBlock();
  const auto& patterns = block->getGCellPatterns();
  const auto& xPattern = patterns.at(0);
  const auto& yPattern = patterns.at(1);
  const int xCount = static_cast<int>(xPattern.getCount());
  const int yCount = static_cast<int>(yPattern.getCount());
  const int cellCount = isH ? yCount : xCount;
  const auto margin = (isH ? yPattern : xPattern).getSpacing() / 2;
  const auto direction = isH ? frPrefRoutingDirEnum::frcHorzPrefRoutingDir
                             : frPrefRoutingDirEnum::frcVertPrefRoutingDir;

  auto configurePanel = [&](FlexTAWorker& worker, int first) {
    const int last = min(first + size - 1, cellCount - 1);
    const frPoint begin = isH ? frPoint(0, first) : frPoint(first, 0);
    const frPoint end = isH ? frPoint(xCount - 1, last) : frPoint(last, yCount - 1);
    frBox beginBox, endBox;
    block->getGCellBox(begin, beginBox);
    block->getGCellBox(end, endBox);
    frBox routeBox(beginBox.left(), beginBox.bottom(), endBox.right(), endBox.top());
    frBox extBox;
    routeBox.bloat(margin, extBox);
    worker.setRouteBox(routeBox);
    worker.setExtBox(extBox);
    worker.setDir(direction);
    worker.setTAIter(iter);
  };

  int sol = 0;
  numPanels = 0;
  if (threads == 1) {
    for (int first = offset; first < cellCount; first += size) {
      FlexTAWorker worker(getDesign(), verbosity);
      configurePanel(worker, first);
      worker.main();
      sol += worker.getNumAssigned();
      ++numPanels;
    }
  } else {
    vector<vector<unique_ptr<FlexTAWorker>>> workers;
    for (int first = offset; first < cellCount; first += size) {
      auto worker = make_unique<FlexTAWorker>(getDesign(), verbosity);
      configurePanel(*worker, first);
      if (workers.empty() || static_cast<int>(workers.back().size()) >= BATCHSIZETA) {
        workers.emplace_back();
      }
      workers.back().push_back(std::move(worker));
    }

    omp_set_num_threads(min(8, threads));
    for (auto &workerBatch: workers) {
      #pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < (int)workerBatch.size(); i++) {
        workerBatch[i]->main_mt();
        #pragma omp critical 
        {
          sol += workerBatch[i]->getNumAssigned();
          numPanels++;
        }
      }
      // Publish each panel's guide edits in batch order after all assignments finish.
      for (int i = 0; i < (int)workerBatch.size(); i++) {
        workerBatch[i]->end();
      }
      workerBatch.clear();
    }
  }
  return sol;
}

void FlexTA::initTA(int size) {
  frTime t;

  if (verbosity > 1) {
    cout <<endl <<"start initial track assignment ..." <<endl;
  }

  auto bottomLNum = getDesign()->getTech()->getBottomLayerNum();
  auto bottomLayer = getDesign()->getTech()->getLayer(bottomLNum);
  if (bottomLayer->getType() != frLayerTypeEnum::ROUTING) {
    bottomLNum++;
    bottomLayer = getDesign()->getTech()->getLayer(bottomLNum);
  }
  bool isBottomLayerH = (bottomLayer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);

  int numAssigned = 0;
  int numPanels = 0;

  // H first
  if (isBottomLayerH) {
    numAssigned = initTA_helper(0, size, 0, true, numPanels);
    if (verbosity > 0) {
      cout <<"Done with " <<numAssigned <<" horizontal wires in " <<numPanels <<" frboxes and ";
    }
    numAssigned = initTA_helper(0, size, 0, false, numPanels);
    if (verbosity > 0) {
      cout <<numAssigned <<" vertical wires in " <<numPanels <<" frboxes." <<endl;
    }
  // V first
  } else {
    numAssigned = initTA_helper(0, size, 0, false, numPanels);
    if (verbosity > 0) {
      cout <<"Done with " <<numAssigned <<" vertical wires in " <<numPanels <<" frboxes and ";
    }
    numAssigned = initTA_helper(0, size, 0, true, numPanels);
    if (verbosity > 0) {
      cout <<numAssigned <<" horizontal wires in " <<numPanels <<" frboxes." <<endl;
    }
  }
}

void FlexTA::searchRepair(int iter, int size, int offset) {
  frTime t;

  if (verbosity > 1) {
    if (iter == -1) {
      cout <<endl <<"start polishing ..." <<endl;
    } else {
      cout <<endl <<"start " <<iter;
      string suffix;
      if (iter == 1 || (iter > 20 && iter % 10 == 1)) {
        suffix = "st";
      } else if (iter == 2 || (iter > 20 && iter % 10 == 2)) {
        suffix = "nd";
      } else if (iter == 3 || (iter > 20 && iter % 10 == 3)) {
        suffix = "rd";
      } else {
        suffix = "th";
      }
      cout <<suffix <<" optimization iteration ..." <<endl;
    }
  }
  auto bottomLNum = getDesign()->getTech()->getBottomLayerNum();
  auto bottomLayer = getDesign()->getTech()->getLayer(bottomLNum);
  if (bottomLayer->getType() != frLayerTypeEnum::ROUTING) {
    bottomLNum++;
    bottomLayer = getDesign()->getTech()->getLayer(bottomLNum);
  }
  bool isBottomLayerH = (bottomLayer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);

  //int sol = 0;
  int numAssigned = 0;
  int numPanels = 0;
  // H first
  if (isBottomLayerH) {
    numAssigned = initTA_helper(iter, size, offset, true, numPanels);
    if (verbosity > 0) {
      cout <<"Done with " <<numAssigned <<" horizontal wires in " <<numPanels <<" frboxes and ";
    }
    numAssigned = initTA_helper(iter, size, offset, false, numPanels);
    if (verbosity > 0) {
      cout <<numAssigned <<" vertical wires in " <<numPanels <<" frboxes." <<endl;
    }
  // V first
  } else {
    numAssigned = initTA_helper(iter, size, offset, false, numPanels);
    if (verbosity > 0) {
      cout <<"Done with " <<numAssigned <<" vertical wires in " <<numPanels <<" frboxes and ";
    }
    numAssigned = initTA_helper(iter, size, offset, true, numPanels);
    if (verbosity > 0) {
      cout <<numAssigned <<" horizontal wires in " <<numPanels <<" frboxes." <<endl;
    }
  }
}

int FlexTA::main() {
  frTime t;
  if (verbosity > 0) {
    cout <<endl <<endl <<"start track assignment" <<endl;
  }
  initTA(50);
  searchRepair(1, 50, 0);
  //searchRepair(2, 50, 0);
  //searchRepair(2, 50, 0);
  //searchRepair(-1, 50, 0);

  if (verbosity > 0) {
    cout <<endl <<"complete track assignment";
    //end();
  }
  if (verbosity > 0) {
    cout <<endl;
    t.print();
    cout <<endl;
  }
  return 0;
}
